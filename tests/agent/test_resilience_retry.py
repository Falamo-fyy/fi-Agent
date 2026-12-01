"""重试、幂等键与补偿路径测试（对应 docs/retry-audit.md 的批次 1–3）。

覆盖的都是"改错了不会报错、只会悄悄重复执行或悄悄不重试"的地方，因此断言
尽量落在可观测事实上（调用次数、节点配置、消息类型），而不是实现细节。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from fiagent.config import Settings
from fiagent.orchestration.graph import NODE_APPROVAL, NODE_MODEL, NODE_PREPARE, NODE_TOOLS, build_graph
from fiagent.session.resilience import (
    PartialModelOutputError,
    is_business_tool_error,
    model_retry_policy,
    retry_call,
    should_retry,
    tool_transport_retry_policy,
)
from fiagent.orchestration.runtime import idempotency_key_from_runtime
from tests.support import ChunkedChatModel, ScriptedChatModel


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, workspace_root=tmp_path, checkpointer_type="memory", **overrides)


class FlakyChatModel(ScriptedChatModel):
    """前 ``fail_times`` 次调用抛异常，之后按脚本返回（用于验证重试确实发生）。"""

    error: Exception = ConnectionError("model down")
    fail_times: int = 1
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return super()._generate(messages, stop, run_manager, **kwargs)


class PartialStreamChatModel(ChunkedChatModel):
    """流式输出先吐两块，随后抛连接错误（模拟"已下发部分 token 后中断"）。"""

    calls: int = 0

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        self.calls += 1
        yield ChatGenerationChunk(message=AIMessageChunk(content="半截"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="回答"))
        raise ConnectionError("stream dropped")


def _invoke(settings: Settings, model: Any, prompt: str = "hi"):
    graph = build_graph(settings, model=model)
    context = SimpleNamespace(settings=settings, thread_id="t1", root=settings.workspace_root)
    return graph.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config={"configurable": {"thread_id": "t1"}},
        context=context,
    )


# ------------------------------------------------------------------ 重试策略配置


def test_only_model_node_has_retry_policy(tmp_path: Path) -> None:
    """重试只挂在 model 上：prepare 纯函数、approval 含 interrupt、tools 整批执行。"""
    graph = build_graph(_settings(tmp_path), model=ScriptedChatModel(script=[]))
    nodes = graph.builder.nodes

    assert nodes[NODE_MODEL].retry_policy is not None
    assert nodes[NODE_PREPARE].retry_policy is None
    assert nodes[NODE_APPROVAL].retry_policy is None
    assert nodes[NODE_TOOLS].retry_policy is None


def test_no_node_sets_timeout(tmp_path: Path) -> None:
    """同步节点不能配 timeout：配了会在 compile 期抛 ValueError。

    本用例固化"不要顺手加 timeout"这一约束；要启用节点超时，必须先做 async 化。
    """
    graph = build_graph(_settings(tmp_path), model=ScriptedChatModel(script=[]))
    for name, node in graph.builder.nodes.items():
        assert node.timeout is None, f"节点 {name} 不应设置 timeout（同步节点会编译失败）"


def test_model_retry_whitelist_excludes_4xx_and_429() -> None:
    """白名单必须是显式的异常类型元组，且不含 4xx / 429。

    默认的 ``default_retry_on`` 只对 httpx 的 5xx 特判，而 ``openai.APIStatusError``
    不是 httpx 异常，401/400/413 会被当成"其它异常"重试。
    """
    policy = model_retry_policy()
    retry_on = policy.retry_on

    assert isinstance(retry_on, tuple), "必须显式给 retry_on，不能退回 default_retry_on"
    assert ConnectionError in retry_on and TimeoutError in retry_on
    assert not issubclass(ValueError, retry_on)
    assert not issubclass(RuntimeError, retry_on)

    openai = pytest.importorskip("openai")
    assert not issubclass(openai.APIStatusError, retry_on), "4xx 状态错误不得重试"
    assert not issubclass(openai.RateLimitError, retry_on), "429 只由 SDK 层处理"


def test_tool_policy_retries_transport_but_not_business_error() -> None:
    """工具层只重试传输故障；业务失败（ToolException）交给模型纠正参数。"""
    from langchain_core.tools import ToolException

    policy = tool_transport_retry_policy()
    assert policy.max_attempts == 2
    assert should_retry(policy, ConnectionError("x")) is True
    assert should_retry(policy, ToolException("bad args")) is False
    assert should_retry(policy, RuntimeError("wrapped")) is False
    assert is_business_tool_error(ToolException("bad args")) is True
    assert is_business_tool_error(ConnectionError("x")) is False


def test_should_retry_handles_callable_and_type_retry_on() -> None:
    """``retry_on`` 三种形态都要正确判定。

    只处理元组而不处理"单个异常类型 / 谓词函数"时，后两者会**静默变成永不重试**，
    这是最难排查的一类回归。
    """
    from langgraph.types import RetryPolicy, default_retry_on

    as_type = RetryPolicy(max_attempts=2, retry_on=ConnectionError)
    assert should_retry(as_type, ConnectionError("x")) is True
    assert should_retry(as_type, ValueError("x")) is False

    as_callable = RetryPolicy(max_attempts=2, retry_on=default_retry_on)
    assert should_retry(as_callable, ConnectionError("x")) is True
    assert should_retry(as_callable, RuntimeError("x")) is False


def test_retry_call_returns_first_success_and_stops_on_business_error() -> None:
    """``retry_call`` 不吞业务异常：不可重试时立即抛出，不消耗重试次数。"""
    from langchain_core.tools import ToolException

    calls = {"n": 0}

    def fail_business() -> str:
        calls["n"] += 1
        raise ToolException("bad args")

    with pytest.raises(ToolException):
        retry_call(fail_business, tool_transport_retry_policy(), describe="测试")
    assert calls["n"] == 1


# ------------------------------------------------------------------ 重试行为


def test_transient_model_error_is_retried_then_succeeds(tmp_path: Path) -> None:
    """传输层故障重试后成功：调用 3 次（首次 + 2 次重试），不进入补偿。"""
    model = FlakyChatModel(script=[AIMessage(content="成功了。")], fail_times=2)
    result = _invoke(_settings(tmp_path), model)

    assert model.calls == 3
    assert result["messages"][-1].content == "成功了。"
    assert not result.get("recovered_from")


def test_exhausted_retries_go_to_recover_with_ai_message(tmp_path: Path) -> None:
    """重试耗尽 → error_handler：写入 AIMessage 并标记 recovered_from。

    写入的必须是 ``AIMessage``：``ToolMessage`` 需要对应的前序 ``tool_calls``，
    否则下一轮请求会被模型 API 拒绝。
    """
    model = FlakyChatModel(script=[AIMessage(content="不应出现。")], fail_times=99)
    result = _invoke(_settings(tmp_path), model)

    assert model.calls == 3
    assert result["recovered_from"] == NODE_MODEL
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert "[recover]" in last.content
    assert not isinstance(last, ToolMessage)


def test_partial_stream_output_is_not_retried(tmp_path: Path) -> None:
    """已下发部分 token 后中断：不重试（否则前端看到重复文本），直接补偿。"""
    model = PartialStreamChatModel()
    result = _invoke(_settings(tmp_path), model)

    assert model.calls == 1
    assert result["recovered_from"] == NODE_MODEL


# ------------------------------------------------------------------ 工具重试范围


#: 工具被调用的参数记录（工具对象是 pydantic 模型，不能挂自定义属性）。
PROBE_OK_SEEN: list[str] = []
PROBE_BOOM_SEEN: list[str] = []


@tool
def probe_ok(value: str) -> str:
    """记录被调用次数并成功返回。"""
    PROBE_OK_SEEN.append(value)
    return f"ok:{value}"


@tool
def probe_boom(value: str) -> str:
    """记录被调用次数并抛传输层异常。"""
    PROBE_BOOM_SEEN.append(value)
    raise ConnectionError("tool down")


def test_tool_retry_does_not_rerun_other_tools_in_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同一批两个工具、第二个失败时，第一个只执行一次。

    节点级重试会把整批从头执行；本用例锁住"按单工具重试"这一实现选择。
    未列入 ``ToolErrorMiddleware`` 白名单的异常（这里是 ``ConnectionError``）
    会按既有设计冒泡终止本轮——本用例同时固定了这一点。
    """
    import fiagent.tools as tools_module

    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "probe_ok", probe_ok)
    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "probe_boom", probe_boom)
    PROBE_OK_SEEN.clear()
    PROBE_BOOM_SEEN.clear()

    calls = [
        {"name": "probe_ok", "args": {"value": "a"}, "id": "c1", "type": "tool_call"},
        {"name": "probe_boom", "args": {"value": "b"}, "id": "c2", "type": "tool_call"},
    ]
    model = ScriptedChatModel(
        script=[AIMessage(content="", tool_calls=calls), AIMessage(content="收尾。")]
    )
    with pytest.raises(ConnectionError) as caught:
        _invoke(_settings(tmp_path), model)

    assert PROBE_OK_SEEN == ["a"], "整批重跑会让第一个工具执行两次"
    assert PROBE_BOOM_SEEN == ["b", "b"], "失败的工具本身应重试一次（max_attempts=2）"
    # 异常类型不被幂等中间件改写，且键以 note 的形式附加在异常上
    notes = getattr(caught.value, "__notes__", [])
    assert any("幂等键=" in note for note in notes)


def test_mcp_tool_without_idempotency_arg_is_not_retried() -> None:
    """未声明 idempotency_arg、也没开 retry 的 MCP 工具不进入可重试集合。"""
    from fiagent.mcp.registry import non_retryable_tools

    # 未启动 MCP 运行时：集合为空，说明判定来自运行时而非硬编码
    assert non_retryable_tools() == frozenset()


# ------------------------------------------------------------------ 幂等键


def _runtime(*, thread_id: str | None = "t1", tool_call_id: str | None = "c1") -> Any:
    config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
    return SimpleNamespace(config=config, tool_call_id=tool_call_id)


def test_idempotency_key_is_stable_and_scoped() -> None:
    """同一 (thread_id, tool_call_id) 恒定；任一变化则换键；缺一返回 None。"""
    first = idempotency_key_from_runtime(_runtime())
    assert first == idempotency_key_from_runtime(_runtime())
    assert len(first) == 64

    assert idempotency_key_from_runtime(_runtime(tool_call_id="c2")) != first
    assert idempotency_key_from_runtime(_runtime(thread_id="t2")) != first
    assert idempotency_key_from_runtime(_runtime(tool_call_id=None)) is None
    assert idempotency_key_from_runtime(_runtime(thread_id=None)) is None


def test_default_retry_is_not_used_anywhere() -> None:
    """防止有人把 retry_on 改回默认值（默认值会把 4xx 当可重试）。"""
    from langgraph.types import default_retry_on

    assert model_retry_policy().retry_on is not default_retry_on


# ------------------------------------------------------------------ 补偿标记的作用域


def test_recovered_from_is_reset_each_turn(tmp_path: Path) -> None:
    """``recovered_from`` 是"本轮"标记，不能跨轮残留。

    状态是会话级（随 checkpoint 持久化）；若 ``prepare`` 不重置它，某个会话失败过
    一次之后，后续每一轮的 ``done`` 事件都会带上上一轮的节点名，把正常收尾误报成
    "本轮失败"。
    """
    from fiagent.orchestration.runtime import build_checkpointer

    settings = _settings(tmp_path)
    checkpointer = build_checkpointer(settings)
    model = FlakyChatModel(script=[AIMessage(content="ok")], fail_times=99)
    graph = build_graph(settings, model=model, checkpointer=checkpointer)
    context = SimpleNamespace(settings=settings, thread_id="t1", root=settings.workspace_root)
    config = {"configurable": {"thread_id": "t1"}}

    first = graph.invoke(
        {"messages": [{"role": "user", "content": "第一轮"}]}, config=config, context=context
    )
    assert first["recovered_from"] == NODE_MODEL

    model.fail_times = 0
    second = graph.invoke(
        {"messages": [{"role": "user", "content": "第二轮"}]}, config=config, context=context
    )
    assert second["recovered_from"] is None, "上一轮的补偿标记泄漏到了本轮"
    assert second["messages"][-1].content == "ok"


# ------------------------------------------------------------------ MCP 幂等声明


def _mcp_settings(tmp_path: Path) -> Settings:
    return _settings(tmp_path)


def test_mcp_config_parses_idempotency_arg(tmp_path: Path) -> None:
    """``idempotency_arg`` 从配置文件读入；缺省为空（= 不支持幂等键）。"""
    from fiagent.mcp.config import MCPConfigError, parse_config

    document = {
        "servers": {
            "readonly": {"command": "uvx", "idempotency_arg": "request_id"},
            "writer": {"command": "uvx"},
        }
    }
    specs = {spec.name: spec for spec in parse_config(document, tmp_path).servers}
    assert specs["readonly"].idempotency_arg == "request_id"
    assert specs["writer"].idempotency_arg is None

    # 空串是最危险的状态："看起来配了"，实际没有可用参数名，必须启动期报错
    with pytest.raises(MCPConfigError, match="idempotency_arg"):
        parse_config({"servers": {"x": {"command": "uvx", "idempotency_arg": ""}}}, tmp_path)


def test_non_retryable_tools_marked_by_missing_idempotency_arg(tmp_path: Path) -> None:
    """未声明幂等参数、也没开 retry 的 server，其工具进入"不重试"集合。"""
    from fiagent.mcp.registry import MCPRuntime, ServerState

    runtime = MCPRuntime(_mcp_settings(tmp_path))
    runtime._servers["w"] = ServerState(
        name="w", transport="stdio", approval=False, idempotency_arg=None, registered=True
    )
    runtime._servers["r"] = ServerState(
        name="r", transport="stdio", approval=False, idempotency_arg="request_id", registered=True
    )
    runtime._tool_owner.update({"mcp__w__write": "w", "mcp__r__read": "r"})
    runtime._rebuild_policy_sets()

    assert runtime.non_retryable_tools == frozenset({"mcp__w__write"})
