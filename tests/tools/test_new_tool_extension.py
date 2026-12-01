"""扩展契约 1 的自动化验收：新增一个 @tool 并注册到 get_tools() 即可被模型调用。

不修改 ``orchestration/factory.py``、不修改 ``main.py``、不修改其它工具——
只往注册表里加一项（这里用 monkeypatch 模拟"在注册表加一行"）。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain.tools import tool

import fiagent.tools as tools_module
from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext
from tests.support import ScriptedChatModel


@tool(parse_docstring=True)
def ping(text: str) -> str:
    """回显一段文本。

    Args:
        text: 要回显的内容。
    """
    return f"pong:{text}"


def test_new_tool_is_registered_and_callable(monkeypatch) -> None:
    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "ping", ping)

    settings = Settings(_env_file=None)
    names = [item.name for item in tools_module.get_tools(settings)]
    assert "ping" in names

    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ping", "args": {"text": "hi"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-new-tool")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "调用 ping"}]},
        config={"configurable": context.configurable()},
        context=context,
    )

    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert tool_messages[0].content == "pong:hi"


def test_new_tool_without_config_flag_is_enabled_by_default(monkeypatch) -> None:
    """新增工具不必同时改 config.py：未登记开关的工具默认启用。"""
    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "ping", ping)
    names = [item.name for item in tools_module.get_tools(Settings(_env_file=None))]
    assert "ping" in names


def test_new_tool_does_not_break_existing_tools(monkeypatch) -> None:
    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "ping", ping)
    names = [item.name for item in tools_module.get_tools(Settings(_env_file=None))]
    assert {"file_view", "text_search", "file_edit"} <= set(names)
