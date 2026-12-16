"""Web 运行事件流（server.runner）单测：纯同步生成器，不依赖 FastAPI。

复用 CLI 测试的同一套假模型与真实 Agent 图，验证：

1. 直接回答 → ``step`` + ``token`` + ``done``；
2. 工具调用 → ``step`` → ``tool_call`` → ``tool_result`` → 下一轮 ``step`` → ``done``；
3. 危险操作 → 流以 ``approval_required`` 结束；批准 / 恢复后真正执行；
4. 挂起期间 :func:`pending_approval_requests` 能查到待审批动作。
"""

from __future__ import annotations

import math
from pathlib import Path

from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from server import runner
from tests.support import ChunkedChatModel, ScriptedChatModel, ThinkingChatModel


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
    )


def _collect(events_iter) -> list[dict]:
    return list(events_iter)


def _agent(settings: Settings, model):
    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def _context_config(settings: Settings, thread_id: str, model_id: str = ""):
    context = RuntimeContext(settings=settings, thread_id=thread_id, model_id=model_id)
    return context, {"configurable": context.configurable()}


def test_direct_answer_emits_tokens_then_done(tmp_path: Path) -> None:
    """流式假模型：回答按 token 增量输出，done 附完整文本。"""
    settings = _settings(tmp_path)
    agent = _agent(settings, ChunkedChatModel(script=[AIMessage(content="你好，我是 flashAgent。", id="a1")]))
    context, config = _context_config(settings, "t-direct")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "你好"}]})
    )

    assert events, "事件流不能为空"
    assert events[0]["type"] == "step", f"模型调用前必须先发 step：{events[0]}"
    assert all(event["type"] == "token" for event in events[1:-1])
    assert events[-1]["type"] == "done"
    streamed = "".join(event["content"] for event in events[1:-1])
    assert streamed == "你好，我是 flashAgent。"
    assert events[-1]["content"] == "你好，我是 flashAgent。"


def test_nonstreaming_model_still_produces_done(tmp_path: Path) -> None:
    """非流式假模型（无 token 回调）：至少要给出 done 完整回答，不能空转。"""
    settings = _settings(tmp_path)
    agent = _agent(settings, ScriptedChatModel(script=[AIMessage(content="你好呀", id="a1")]))
    context, config = _context_config(settings, "t-nonstream")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "你好"}]})
    )
    assert [event["type"] for event in events] == ["done"]
    assert events[0]["content"] == "你好呀"


def test_done_reports_model_and_output_speed(tmp_path: Path) -> None:
    """``done`` 带本轮模型与输出速度：模型取运行配置的标识，token 按字符估算。"""
    settings = _settings(tmp_path)
    answer = "输出统计八个字"
    agent = _agent(
        settings,
        ChunkedChatModel(
            chunk_delay=0.01,
            script=[AIMessage(content=answer, id="a1")],
        ),
    )
    context, config = _context_config(settings, "t-stats", model_id="custom:m1")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "你好"}]})
    )

    stats = events[-1]["stats"]
    # 消息 id 由框架落库时生成（不是脚本里给的 id），历史恢复靠它回填这一行
    assert stats["message_id"]
    assert stats["model"] == "custom:m1"
    # 假模型不回 usage：按字符数折算（向上取整），并标记为估算值
    assert stats["estimated"] is True
    assert stats["output_tokens"] == math.ceil(
        len(answer) / settings.agent_token_chars_per_token
    )
    assert stats["generation_ms"] > 0
    assert stats["tokens_per_second"] > 0
    assert stats["first_token_ms"] >= 0


def test_model_label_prefers_response_metadata() -> None:
    """厂商回填的 model_name 优先于运行配置里的模型标识。"""
    message = AIMessage(content="x", response_metadata={"model_name": "deepseek-chat"})
    assert runner._model_label(message, None) == "deepseek-chat"
    context = RuntimeContext(settings=None, model_id="custom:abc")
    assert runner._model_label(AIMessage(content="x"), context) == "custom:abc"


def test_usage_metadata_overrides_estimate(tmp_path: Path) -> None:
    """厂商回了 ``usage_metadata`` 时用实测 token，不再按字符估算。"""

    class _UsageModel(ScriptedChatModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
            from langchain_core.messages import AIMessageChunk
            from langchain_core.outputs import ChatGenerationChunk

            self.seen_messages.append(list(messages))
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="你好",
                    usage_metadata={"input_tokens": 5, "output_tokens": 42, "total_tokens": 47},
                )
            )

    settings = _settings(tmp_path)
    agent = _agent(settings, _UsageModel(script=[AIMessage(content="你好", id="a1")]))
    context, config = _context_config(settings, "t-usage")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "你好"}]})
    )

    stats = events[-1]["stats"]
    assert stats["output_tokens"] == 42
    assert stats["estimated"] is False


def test_thinking_stream_emits_reasoning_before_answer(tmp_path: Path) -> None:
    """扩展思考：``thinking`` 块以 ``reasoning`` 事件增量输出，且不混进回答。"""
    settings = _settings(tmp_path)
    model = ThinkingChatModel(script=[AIMessage(content="答案是 42。", id="a1")])
    agent = _agent(settings, model)
    context, config = _context_config(settings, "t-think")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "算一下"}]})
    )

    types = [event["type"] for event in events]
    assert types[0] == "step"
    assert types[1] == "reasoning", f"思考必须先于回答：{types}"
    reasoning = "".join(event["content"] for event in events if event["type"] == "reasoning")
    assert reasoning == model.reasoning
    answer = "".join(event["content"] for event in events if event["type"] == "token")
    assert answer == "答案是 42。"
    assert model.reasoning not in answer, "思考内容不能混进回答 token"
    assert events[-1]["content"] == "答案是 42。"
    # 思考也算模型产出：统计里包含 reasoning 的字符数
    assert events[-1]["stats"]["message_id"]


def test_done_never_replays_previous_turn_answer(tmp_path: Path) -> None:
    """本轮只有思考、没有正文时，``done`` 不能回退到上一轮的回答。

    真实故障：模型在 ``max_tokens`` 处被截断，整轮只剩 thinking 块。早期实现从
    全量历史倒序找"最后一条有正文的 AI 消息"，会跨过用户消息取到上一轮的回答，
    前端据 ``done.content`` 新建气泡，表现为"把上一轮回复又发了一遍"。
    """
    settings = _settings(tmp_path)
    agent = _agent(
        settings,
        ScriptedChatModel(
            script=[
                AIMessage(content="第一轮的回答。", id="a1"),
                AIMessage(
                    content=[{"type": "thinking", "thinking": "还没写完就被截断", "index": 0}],
                    response_metadata={"stop_reason": "max_tokens"},
                    id="a2",
                ),
            ]
        ),
    )
    context, config = _context_config(settings, "t-turn-scope")

    first = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "第一个问题"}]})
    )
    assert first[-1]["content"] == "第一轮的回答。"

    second = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "第二个问题"}]})
    )
    assert second[-1]["content"] == "", f"不能把上一轮回答当成这一轮结果：{second[-1]}"
    assert second[-1]["truncated"] is True


def test_reasoning_of_skips_empty_and_signature_blocks() -> None:
    """``reasoning_of`` 只取 thinking 文本；签名收尾块与正文块都不算思考。"""
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "第一步", "index": 0},
            {"type": "thinking", "signature": "sig", "thinking": "", "index": 0},
            {"type": "text", "text": "结论"},
        ]
    )
    assert runner.reasoning_of(message) == "第一步"
    assert runner.text_of(message) == "结论"
    # 纯文本消息没有思考内容
    assert runner.reasoning_of(AIMessage(content="没有思考")) == ""


def test_tool_flow_emits_call_result_done(tmp_path: Path) -> None:
    """工具调用：tool_call（增量参数拼完整才发）→ tool_result → done。"""
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    settings = _settings(tmp_path)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "file_view", "args": {"path": "app.py"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="文件内容是 VALUE = 1。", id="a1"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context_config(settings, "t-tool")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "看看 app.py"}]})
    )

    types = [event["type"] for event in events]
    # 第一次模型调用：step → tool_call → tool_result；第二次：step → token…→ done
    assert types[:3] == ["step", "tool_call", "tool_result"], f"事件顺序不对：{types}"
    assert types[3] == "step", f"工具执行完后的模型调用必须另起一个 step：{types}"
    assert types[-1] == "done"
    assert all(t == "token" for t in types[4:-1]), f"中间应当全是回答 token：{types}"

    call, result = events[1], events[2]
    assert events[0]["id"] == "step-1"
    assert events[3]["id"] == "step-2"
    assert call["name"] == "file_view"
    assert call["args"] == {"path": "app.py"}
    assert result["name"] == "file_view"
    assert "VALUE = 1" in result["content"]
    assert result["is_error"] is False

    streamed = "".join(event["content"] for event in events[4:-1])
    assert streamed == "文件内容是 VALUE = 1。"
    assert events[-1]["content"] == "文件内容是 VALUE = 1。"


def test_step_is_emitted_once_per_model_call(tmp_path: Path) -> None:
    """step 与模型调用 1:1：并行工具调用共享同一个 step，下一轮才开新 step。"""
    (tmp_path / "a.py").write_text("AAA\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("BBB\n", encoding="utf-8")
    settings = _settings(tmp_path)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "file_view", "args": {"path": "a.py"}, "id": "c1", "type": "tool_call"},
                    {"name": "file_view", "args": {"path": "b.py"}, "id": "c2", "type": "tool_call"},
                ],
            ),
            AIMessage(content="两个文件都看过了。", id="a2"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context_config(settings, "t-step")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "看看两个文件"}]})
    )

    steps = [event for event in events if event["type"] == "step"]
    assert [event["id"] for event in steps] == ["step-1", "step-2"]

    types = [event["type"] for event in events]
    second_step = types.index("step", 1)
    # 两个并行调用及其结果都在 step-1 内；step-2 之后才是最终回答
    assert types[1:2] == ["tool_call"]
    assert types[:second_step].count("tool_call") == 2
    assert types[:second_step].count("tool_result") == 2
    assert all(t == "token" for t in types[second_step + 1 : -1])
    assert types[-1] == "done"


def test_approval_flow_suspend_approve_and_execute(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    settings = _settings(tmp_path)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "rmdir /s /q build"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已删除 build 目录。", id="a1"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context_config(settings, "t-approval")

    first = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "删掉 build 目录"}]})
    )
    assert [event["type"] for event in first] == ["step", "tool_call", "approval_required"]
    requests = first[-1]["requests"]
    assert requests[0]["name"] == "shell"
    assert requests[0]["args"]["command"] == "rmdir /s /q build"
    assert build.exists(), "挂起期间目录必须还在"

    # 挂起状态可被独立查询（刷新页面后恢复审批卡片用）
    assert runner.pending_approval_requests(agent, config) == requests

    second = _collect(runner.iter_agent_events(agent, context, config, runner.resume_input(len(requests), True)))
    types = [event["type"] for event in second]
    # 恢复时不重放 tool_call，直接执行
    assert types[0] == "tool_result"
    assert types[1] == "step", f"审批恢复后的模型调用也要开新 step：{types}"
    assert types[-1] == "done"
    assert second[0]["is_error"] is False
    assert not build.exists(), "批准后命令应当真的执行"
    assert "".join(e["content"] for e in second[2:-1]) == "已删除 build 目录。"
    assert second[-1]["content"] == "已删除 build 目录。"


def test_rejected_operation_is_not_executed(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    settings = _settings(tmp_path)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "rmdir /s /q build"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="好的，已保留目录。", id="a1"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context_config(settings, "t-reject")

    first = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "删掉 build 目录"}]})
    )
    assert first[-1]["type"] == "approval_required"

    second = _collect(runner.iter_agent_events(agent, context, config, runner.resume_input(1, False)))
    result = next(event for event in second if event["type"] == "tool_result")
    assert result["is_error"] is True
    assert build.exists(), "拒绝后目录必须还在"


def test_empty_args_are_not_emitted_early() -> None:
    """参数增量还没到（空串）时绝不能提前发 tool_call（真实模型的常见形态）。"""
    assert runner._try_parse_args("") is None
    assert runner._try_parse_args('{"path": ') is None


def test_pending_tool_call_flushed_before_result() -> None:
    """零参数工具：执行前兜底补齐 tool_call（参数为空对象），保证前端能看到调用。"""
    pending = {"c1": {"name": "shell", "args_str": "", "emitted": False}}
    events = runner._flush_pending_tool_calls(pending)
    assert events == [{"type": "tool_call", "id": "c1", "name": "shell", "args": {}}]
    # 只发一次
    assert runner._flush_pending_tool_calls(pending) == []


def test_model_failure_becomes_error_event(tmp_path: Path) -> None:
    """模型重试耗尽 → ``error_handler`` 收尾：下发带 ``recovered_from`` 的 ``done``。

    与本框架的补偿语义一致：失败不伪装成成功，但也走同一条收尾链路，
    前端能同时看到"本轮失败于哪个节点"与已产生的部分回答。
    """

    class _ExplodingModel(ScriptedChatModel):
        def _generate(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise RuntimeError("模拟模型故障")

    settings = _settings(tmp_path)
    agent = _agent(settings, _ExplodingModel(script=[]))
    context, config = _context_config(settings, "t-error")

    events = _collect(
        runner.iter_agent_events(agent, context, config, {"messages": [{"role": "user", "content": "hi"}]})
    )
    assert events and events[-1]["type"] == "done"
    assert events[-1]["recovered_from"] == "model"
    assert "模拟模型故障" in events[-1]["content"]
