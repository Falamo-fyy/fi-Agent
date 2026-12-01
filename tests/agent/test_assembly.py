"""装配层测试：模型可替换、图节点固定、包装链顺序可断言。"""

from __future__ import annotations

from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from fiagent.config import Settings
from fiagent.orchestration.factory import build_agent, build_model
from fiagent.orchestration.tool_wrappers import compose_wrappers


def _request(name: str = "file_view") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": "c1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,
    )


def test_graph_nodes_are_explicit() -> None:
    settings = Settings(_env_file=None, tool_enable_shell=True)
    agent = build_agent(settings)
    nodes = set(agent.get_graph().nodes)
    assert {"prepare", "model", "question", "approval", "tools"} <= nodes


def test_model_is_config_driven() -> None:
    first = build_model(Settings(_env_file=None, model="openai:gpt-4o-mini"))
    second = build_model(Settings(_env_file=None, model="openai:gpt-4.1-mini"))
    assert first.model_name == "gpt-4o-mini"
    assert second.model_name == "gpt-4.1-mini"


def test_agent_accepts_injected_model() -> None:
    from tests.support import ScriptedChatModel

    settings = Settings(_env_file=None)
    agent = build_agent(settings, model=ScriptedChatModel(script=[]))
    assert "model" in set(agent.get_graph().nodes)


def test_wrappers_run_in_declared_order() -> None:
    """列表第一个是最外层：进入顺序 1 → 2，返回顺序 2 → 1。"""
    calls: list[str] = []

    def outer(request: ToolCallRequest, handler) -> ToolMessage:
        calls.append("outer-in")
        message = handler(request)
        calls.append("outer-out")
        return message

    def inner(request: ToolCallRequest, handler) -> ToolMessage:
        calls.append("inner-in")
        message = handler(request)
        calls.append("inner-out")
        return message

    def executor(request: ToolCallRequest) -> ToolMessage:
        calls.append("tool")
        return ToolMessage(content="ok", tool_call_id="c1")

    composed = compose_wrappers([outer, inner])
    assert composed is not None
    composed(_request(), executor)
    assert calls == ["outer-in", "inner-in", "tool", "inner-out", "outer-out"]


def test_empty_wrapper_chain_returns_none() -> None:
    assert compose_wrappers([]) is None
