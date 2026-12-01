"""显式 StateGraph 编排测试：图结构、工具循环、审批中断、事件流与 checkpoint。

不联网、不消耗真实 token：全部用 :class:`tests.support.ScriptedChatModel` 驱动。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from fiagent.config import Settings
from fiagent.guardrails.approval import build_decisions, extract_action_requests
from fiagent.main import apply_overrides, build_parser
from fiagent.orchestration.factory import build_agent
from fiagent.orchestration.graph import (
    NODE_APPROVAL,
    NODE_MODEL,
    NODE_PREPARE,
    NODE_TOOLS,
    build_graph,
)
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from server.runner import iter_agent_events, pending_approval_requests
from tests.support import ChunkedChatModel, ScriptedChatModel

DANGEROUS = "rmdir /s /q build"


def _settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        **overrides,
    )


def _agent(settings: Settings, model: ScriptedChatModel):
    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def _context(settings: Settings, thread_id: str = "t1") -> tuple[RuntimeContext, dict]:
    context = RuntimeContext(settings=settings, thread_id=thread_id)
    return context, {"configurable": context.configurable()}


def _call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _deleting_model() -> ScriptedChatModel:
    return ScriptedChatModel(
        script=[
            AIMessage(content="", tool_calls=[_call("shell", {"command": DANGEROUS})]),
            AIMessage(content="已完成。"),
        ]
    )


def _assert_paired(messages) -> None:
    """校验"每个 tool_call 都紧跟结果、且没有孤儿结果"，即模型 API 要求的序列。"""
    pending: dict[str, None] = {}
    for message in messages:
        if message.type == "tool":
            assert message.tool_call_id in pending, f"孤儿 tool_result：{message.tool_call_id}"
            pending.pop(message.tool_call_id)
            continue
        assert not pending, f"悬空 tool_call：{sorted(pending)}"
        if message.type == "ai":
            pending = {str(call.get("id")): None for call in message.tool_calls or []}
    assert not pending, f"悬空 tool_call：{sorted(pending)}"


# ------------------------------------------------------------------ 装配


def test_explicit_graph_structure(tmp_path: Path) -> None:
    graph = build_graph(_settings(tmp_path), model=ScriptedChatModel(script=[]))
    nodes = set(graph.get_graph().nodes)
    assert {NODE_PREPARE, NODE_MODEL, NODE_APPROVAL, NODE_TOOLS} <= nodes

    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert ("__start__", NODE_PREPARE) in edges
    assert (NODE_PREPARE, NODE_MODEL) in edges
    # 工具执行后重新计算策略
    assert (NODE_TOOLS, NODE_PREPARE) in edges
    assert (NODE_MODEL, NODE_APPROVAL) in edges
    assert (NODE_MODEL, NODE_TOOLS) in edges

    conditional = {edge.source for edge in graph.get_graph().edges if bool(edge.conditional)}
    assert {NODE_MODEL, NODE_APPROVAL} <= conditional


def test_cli_always_builds_explicit_graph(tmp_path: Path) -> None:
    agent = build_agent(_settings(tmp_path), model=ScriptedChatModel(script=[]))
    assert NODE_PREPARE in set(agent.get_graph().nodes)

    args = build_parser().parse_args(["hello"])
    overridden = apply_overrides(Settings(_env_file=None), args)
    assert overridden.model


# ------------------------------------------------------------------ 工具循环


def test_readonly_flow_completes(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello-stategraph", encoding="utf-8")
    settings = _settings(tmp_path)
    model = ScriptedChatModel(
        script=[
            AIMessage(content="", tool_calls=[_call("file_view", {"path": "note.txt"})]),
            AIMessage(content="完成"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context(settings)

    result = agent.invoke(
        {"messages": [HumanMessage(content="看一下 note.txt")]}, config=config, context=context
    )

    assert result["messages"][-1].content == "完成"
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages and "hello-stategraph" in tool_messages[0].content


def test_runtime_context_and_tool_policy_are_applied(tmp_path: Path) -> None:
    """显式图必须注入 ToolRuntime.context，并按意图收窄工具。"""
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    settings = _settings(tmp_path)
    model = ScriptedChatModel(
        script=[
            AIMessage(content="", tool_calls=[_call("file_view", {"path": "note.txt"})]),
            AIMessage(content="完成"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context(settings, "thread-42")

    agent.invoke(
        {"messages": [HumanMessage(content="看一下 note.txt")]}, config=config, context=context
    )

    # 只读意图收窄到 file_view + text_search + skill_read + 始终可见的 ask_user；
    # 工具仍能通过 runtime.context 取到配置
    assert model.bound_tools[0] == ["file_view", "text_search", "skill_read", "ask_user"]
    system_message = model.seen_messages[0][0]
    assert isinstance(system_message, SystemMessage)
    assert str(context.root) in system_message.content
    assert "thread-42" in system_message.content


def test_checkpoint_resume_keeps_message_history(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="第一答"), AIMessage(content="第二答")])
    agent = _agent(settings, model)
    context, config = _context(settings, "resume-thread")

    agent.invoke({"messages": [HumanMessage(content="问题一")]}, config=config, context=context)
    result = agent.invoke(
        {"messages": [HumanMessage(content="问题二")]}, config=config, context=context
    )

    user_texts = [m.content for m in result["messages"] if m.type == "human"]
    assert user_texts == ["问题一", "问题二"]
    assert result["messages"][-1].content == "第二答"


# ------------------------------------------------------------------ 审批与安全


def test_dangerous_command_interrupts_and_can_be_approved(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path, tool_enable_shell=True)
    agent = _agent(settings, _deleting_model())
    context, config = _context(settings, "t-approve")

    result = agent.invoke(
        {"messages": [HumanMessage(content="删掉 build 目录")]}, config=config, context=context
    )
    interrupts = result.get("__interrupt__")
    assert interrupts, "危险命令应产生人工授权中断"
    assert build.exists()
    requests = extract_action_requests(interrupts)
    assert requests and requests[0]["args"]["command"] == DANGEROUS
    assert pending_approval_requests(agent, config), "Web 侧应能查到挂起的审批"

    agent.invoke(Command(resume=build_decisions([True])), config=config, context=context)
    assert not build.exists()


def test_dangerous_command_can_be_rejected(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path, tool_enable_shell=True)
    agent = _agent(settings, _deleting_model())
    context, config = _context(settings, "t-reject")

    first = agent.invoke(
        {"messages": [HumanMessage(content="删掉 build 目录")]}, config=config, context=context
    )
    assert first.get("__interrupt__")

    result = agent.invoke(
        Command(resume=build_decisions([False])), config=config, context=context
    )
    assert build.exists()
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages and "reject" in tool_messages[0].content.lower()


def test_rejected_calls_stay_declared_in_ai_message(tmp_path: Path) -> None:
    """全部拒绝：AI 消息保留 tool_call，拒绝只体现在结果里。

    回归线上事故：审批节点把被拒调用从 ``tool_calls`` 删掉，而 ``content`` 里的
    ``tool_use`` 块原样保留，紧随其后又写了被拒 ``ToolMessage``。请求序列变成
    "assistant 最后一块是 tool_use、下一条 user 里没有 tool_result"，Anthropic 以 400
    ``tool call result does not follow tool call``（2013）拒绝；坏历史随 checkpoint
    持久化，之后每一轮都在同一处失败。
    """
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path, tool_enable_shell=True)
    agent = _agent(settings, _deleting_model())
    context, config = _context(settings, "t-reject-paired")

    first = agent.invoke(
        {"messages": [HumanMessage(content="删掉 build 目录")]}, config=config, context=context
    )
    assert first.get("__interrupt__")

    result = agent.invoke(
        Command(resume=build_decisions([False])), config=config, context=context
    )

    messages = result["messages"]
    _assert_paired(messages)
    declaring = [message for message in messages if message.type == "ai" and message.tool_calls]
    assert declaring, "被拒的调用不能从 AI 消息里消失（content 里仍有 tool_use）"
    rejected = [m for m in messages if m.type == "tool" and "[approval] rejected" in m.content]
    assert [m.tool_call_id for m in rejected] == [call["id"] for call in declaring[-1].tool_calls]
    assert build.exists(), "被拒的调用不能执行"


def test_partial_approval_runs_only_approved_calls(tmp_path: Path) -> None:
    """部分拒绝：批准的照常执行，被拒的短路成拒绝结果，配对仍然完整。"""
    approved_dir = tmp_path / "build-a"
    rejected_dir = tmp_path / "build-b"
    for directory in (approved_dir, rejected_dir):
        directory.mkdir()
        (directory / "artifact.txt").write_text("x", encoding="utf-8")

    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("shell", {"command": "rmdir /s /q build-a"}, "c1"),
                    _call("shell", {"command": "rmdir /s /q build-b"}, "c2"),
                ],
            ),
            AIMessage(content="已完成。"),
        ]
    )
    settings = _settings(tmp_path, tool_enable_shell=True)
    agent = _agent(settings, model)
    context, config = _context(settings, "t-partial")

    first = agent.invoke(
        {"messages": [HumanMessage(content="删掉两个目录")]}, config=config, context=context
    )
    assert len(extract_action_requests(first.get("__interrupt__"))) == 2

    result = agent.invoke(
        Command(resume=build_decisions([True, False])), config=config, context=context
    )

    _assert_paired(result["messages"])
    assert not approved_dir.exists(), "批准的调用应执行"
    assert rejected_dir.exists(), "被拒的调用不能执行"
    rejected = [m for m in result["messages"] if m.type == "tool" and "[approval] rejected" in m.content]
    assert [m.tool_call_id for m in rejected] == ["c2"]


def test_approval_disabled_blocks_dangerous_command(tmp_path: Path) -> None:
    """审批关闭时不进入 approval 节点，由安全护栏直接拒绝。"""
    build = tmp_path / "build"
    build.mkdir()
    settings = _settings(tmp_path, tool_enable_shell=True, middleware_enable_approval=False)
    agent = _agent(settings, _deleting_model())
    context, config = _context(settings, "t-noapproval")

    result = agent.invoke(
        {"messages": [HumanMessage(content="删掉 build 目录")]}, config=config, context=context
    )
    assert not result.get("__interrupt__")
    assert build.exists()
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages and "[safety]" in tool_messages[0].content


# ------------------------------------------------------------------ 提问中断


def test_ask_user_interrupts_and_resumes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    args = {
        "questions": [
            {
                "question": "目标环境？",
                "options": [{"value": "test", "label": "测试"}, {"value": "prod", "label": "生产"}],
            }
        ]
    }
    model = ScriptedChatModel(
        script=[
            AIMessage(content="", tool_calls=[_call("ask_user", args)]),
            AIMessage(content="收到答案"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context(settings, "t-ask")

    first = agent.invoke(
        {"messages": [HumanMessage(content="帮我查一下数据")]}, config=config, context=context
    )
    interrupts = first.get("__interrupt__")
    assert interrupts
    requests = interrupts[0].value["question_requests"]
    question_id = requests[0]["questions"][0]["id"]

    result = agent.invoke(
        Command(
            resume={
                "answers": {
                    requests[0]["tool_call_id"]: {
                        "answers": [
                            {"question_id": question_id, "selected": ["test"], "custom": ""}
                        ],
                        "skipped": False,
                    }
                }
            }
        ),
        config=config,
        context=context,
    )

    _assert_paired(result["messages"])
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert tool_messages and "测试" in tool_messages[0].content
    assert result["messages"][-1].content == "收到答案"


# ------------------------------------------------------------------ Web 事件流


def test_stream_events_remain_compatible(tmp_path: Path) -> None:
    """显式图在 stream_mode='messages' 下仍产出 Web 端约定的事件序列。"""
    (tmp_path / "note.txt").write_text("stream-content", encoding="utf-8")
    settings = _settings(tmp_path)
    model = ChunkedChatModel(
        script=[
            AIMessage(content="", tool_calls=[_call("file_view", {"path": "note.txt"})]),
            AIMessage(content="答案完成"),
        ]
    )
    agent = _agent(settings, model)
    context, config = _context(settings, "t-stream")

    events = list(
        iter_agent_events(
            agent, context, config, {"messages": [HumanMessage(content="看一下 note.txt")]}
        )
    )
    types = [event["type"] for event in events]
    assert "tool_call" in types
    assert "tool_result" in types
    assert "token" in types
    assert types[-1] == "done"
    assert events[-1]["content"] == "答案完成"


@pytest.mark.parametrize("command", ["rmdir /s /q build", "rm -rf build"])
def test_deletion_commands_are_recognized(command: str, tmp_path: Path) -> None:
    from fiagent.guardrails.command_policy import CommandPolicy

    policy = CommandPolicy(_settings(tmp_path))
    assert policy.evaluate(command).needs_approval
