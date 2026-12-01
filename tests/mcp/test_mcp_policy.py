"""MCP 与既有策略层的交互测试（不启动子进程）。

两个接入点各有一个"会静默失效"的坑，这里分别锁住：

1. **工具可见性**：``select_visible_tools`` 用意图关键词白名单收窄工具集。
   规则表只能枚举本仓库的工具名，MCP 工具不在其中；若不按前缀豁免，
   用户说"看一下 xx"时 MCP 工具会整体消失，且没有任何报错。
2. **审批登记**：``needs_approval`` 只对登记过的工具挂起。
   不登记等于外部工具默认全放行，绕过现有全部安全护栏。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool

from fiagent.config import Settings
from fiagent.guardrails.approval import describe_mcp_call, describe_shell_call, needs_approval
from fiagent.guardrails.command_policy import CommandPolicy
from fiagent.orchestration.tool_policy import select_visible_tools


def _tool(name: str) -> BaseTool:
    """构造一个只用于可见性判定的空壳工具。"""
    return StructuredTool(
        name=name,
        description="测试用工具",
        func=lambda **_: "ok",
        args_schema={"type": "object", "properties": {}},
    )


class _StubRuntime:
    """只提供审批集合的最小运行时替身。"""

    def __init__(self, approval_tools: frozenset[str]) -> None:
        self.approval_tools = approval_tools
        self.non_retryable_tools = frozenset()

    def close(self) -> None:
        pass


@pytest.fixture
def mcp_tools() -> list[BaseTool]:
    return [
        _tool("file_view"),
        _tool("text_search"),
        _tool("skill_read"),
        _tool("mcp__db__query"),
        _tool("mcp__db__write"),
        _tool("ask_user"),
    ]


def test_mcp_tools_survive_intent_narrowing(mcp_tools: list[BaseTool]) -> None:
    """命中"只看不改"的意图时，内置的写工具被隐藏，但 MCP 工具必须保留。"""
    visible = select_visible_tools([HumanMessage(content="看一下这张订单的流水")], mcp_tools)

    assert visible is not None
    names = [tool.name for tool in visible]
    assert "mcp__db__query" in names
    assert "mcp__db__write" in names
    assert "ask_user" in names


def test_no_rule_still_keeps_everything(mcp_tools: list[BaseTool]) -> None:
    """没有规则命中时不收窄（既有语义不变）。"""
    assert select_visible_tools([HumanMessage(content="今天天气")], mcp_tools) is None


def test_mcp_tools_require_approval_when_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """``approval=true`` 的 server 工具必须命中审批判定。"""
    monkeypatch.setattr(
        "fiagent.mcp.registry._CURRENT",
        _StubRuntime(frozenset({"mcp__db__query", "mcp__db__write"})),
    )
    policy = CommandPolicy(Settings(_env_file=None))

    assert needs_approval("mcp__db__query", {}, policy) is True
    assert needs_approval("mcp__db__write", {}, policy) is True
    # 未登记的内置只读工具不审批
    assert needs_approval("file_view", {"path": "a.py"}, policy) is False


def test_mcp_not_registered_means_no_extra_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """MCP 未启用时判定不变：只有命中命令策略的 shell 需要审批。"""
    monkeypatch.setattr("fiagent.mcp.registry._CURRENT", None)
    policy = CommandPolicy(Settings(_env_file=None))

    assert needs_approval("mcp__db__query", {}, policy) is False
    assert needs_approval("shell", {"command": "pytest -q"}, policy) is False
    assert needs_approval("shell", {"command": "rm -rf build"}, policy) is True


def test_describe_mcp_call_does_not_repeat_name_and_args() -> None:
    """审批说明不重复工具名与参数。

    工具名与参数由中断载荷的 ``name`` / ``args`` 单独携带，界面各自渲染一遍。
    若 ``description`` 再抄一遍，同一个信息会在审批卡片上出现两次（参数既有
    纯文本又有 JSON 块），可读性反而变差。
    """
    long_sql = "x" * 2000
    text = describe_mcp_call({"name": "mcp__db__query", "args": {"sql": long_sql}})

    # 不含工具全名、不含参数原文、不含超长 SQL
    assert "mcp__db__query" not in text
    assert long_sql not in text
    assert "x" * 100 not in text
    # 但要说明这是外部工具，并指出是哪个 server
    assert "外部工具" in text
    assert "db" in text


def test_describe_shell_call_does_not_repeat_command() -> None:
    """shell 的审批说明同样不重复命令原文（命令由 args["command"] 承载）。"""
    text = describe_shell_call({"name": "shell", "args": {"command": "rm -rf build"}})

    assert "rm -rf build" not in text
    assert "授权" in text
