"""MCP 的纯单元测试：命名收敛、注册表 diff、审批判定。

这几处不需要真实 server，但都是"改坏了不会报错、只会在别处表现为怪现象"的地方：

* 工具名超长时若不收敛，部分厂商会直接拒绝整轮请求；
* 注册表 diff 若只加不删，模型会看到指向已消失工具的条目；
* 审批判定若在两条编排链路各写一份，新增来源时必然漏改一边；
* 入参 schema 若照搬 server 原文，零参工具会让 ``BaseTool.args`` 抛 ``KeyError``。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.types import CallToolResult, TextContent, Tool

from fiagent.guardrails.approval import needs_approval
from fiagent.guardrails.command_policy import CommandPolicy
from fiagent.config import Settings
from fiagent.mcp.config import MCPServerSpec
from fiagent.mcp.constants import MAX_TOOL_NAME_LENGTH, qualified_tool_name
from fiagent.mcp.registry import MCPRuntime
from fiagent.mcp.tools import build_sync_tool
from fiagent.tools import TOOL_REGISTRY


def _tool(name: str) -> Tool:
    """构造一个最小的工具定义（只需名字与空参数 schema）。"""
    return Tool(name=name, inputSchema={"type": "object", "properties": {}})


class _FakeConnection:
    """只提供清单接口的连接替身（不建立真实连接）。"""

    def __init__(self, tools: list[Tool]) -> None:
        self.tools = tools

    def list_resources(self) -> list[object]:
        return []


# ------------------------------------------------------------------ 工具名收敛


def test_short_names_are_returned_as_is() -> None:
    assert qualified_tool_name("fs", "read_file") == "mcp__fs__read_file"


def test_names_never_exceed_model_limit_even_at_worst_case() -> None:
    """server 与 tool 都取允许的最大长度（48）时，结果仍必须 ≤64。

    这正是回归点：早期实现在超长分支里把 server 段原样保留再拼 24+8 字符，
    最坏能拼出 88 字符，而对端厂商的上限是 64。
    """
    name = qualified_tool_name("s" * 48, "t" * 48)

    assert len(name) <= MAX_TOOL_NAME_LENGTH
    # 前缀与分隔符保留，便于识别来源
    assert name.startswith("mcp__")
    assert "__" in name


def test_truncation_keeps_tool_tail_for_disambiguation() -> None:
    """工具名保留尾部：MCP 工具名多以动作结尾，尾部比前缀更有区分度。"""
    name = qualified_tool_name("server", "a" * 40 + "_write")

    assert name.endswith("_write")
    assert len(name) <= MAX_TOOL_NAME_LENGTH


# ------------------------------------------------------------------ 注册表 diff


def test_apply_server_tools_removes_disappeared_tools(tmp_path: Path) -> None:
    """server 下线的工具必须从注册表摘掉，否则模型会调用到不存在的工具。"""
    settings = Settings(_env_file=None)
    runtime = MCPRuntime(settings)
    spec = MCPServerSpec(name="fake", transport="stdio", command="python")
    connection = _FakeConnection([_tool("keep"), _tool("drop")])
    try:
        assert set(runtime._apply_server_tools(spec, connection)) == {  # noqa: SLF001
            "mcp__fake__keep",
            "mcp__fake__drop",
        }

        connection.tools = [_tool("keep")]
        assert set(runtime._apply_server_tools(spec, connection)) == {"mcp__fake__keep"}  # noqa: SLF001

        assert "mcp__fake__drop" not in TOOL_REGISTRY
        assert runtime.owner_of("mcp__fake__keep") == "fake"
    finally:
        runtime.close()


def test_apply_server_tools_replaces_changed_definition(tmp_path: Path) -> None:
    """同名字段变化（描述/schema）要就地替换，而不是抛"工具名冲突"。"""
    settings = Settings(_env_file=None)
    runtime = MCPRuntime(settings)
    spec = MCPServerSpec(name="fake", transport="stdio", command="python")
    connection = _FakeConnection([_tool("q")])
    try:
        runtime._apply_server_tools(spec, connection)  # noqa: SLF001
        first = TOOL_REGISTRY["mcp__fake__q"]

        connection.tools = [Tool(name="q", description="变了", inputSchema={"type": "object", "properties": {}})]
        runtime._apply_server_tools(spec, connection)  # noqa: SLF001

        assert TOOL_REGISTRY["mcp__fake__q"] is not first
        assert "变了" in TOOL_REGISTRY["mcp__fake__q"].description
    finally:
        runtime.close()


# ------------------------------------------------------------------ 审批判定


def test_needs_approval_dispatches_by_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """三类来源各走各的规则，且只有一份实现（中间件与显式图共用）。"""
    policy = CommandPolicy(Settings(_env_file=None))
    monkeypatch.setattr(
        "fiagent.guardrails.approval.approval_required_tools",
        lambda: frozenset({"mcp__db__query"}),
    )

    # MCP：按 server 开关（已登记即需审批，与命令内容无关）
    assert needs_approval("mcp__db__query", {}, policy) is True
    assert needs_approval("mcp__db__other", {}, policy) is False
    # shell：按命令三级策略
    assert needs_approval("shell", {"command": "rmdir /s /q build"}, policy) is True
    assert needs_approval("shell", {"command": "pytest -q"}, policy) is False
    # 其余内置工具：不需要审批
    assert needs_approval("file_view", {"path": "a.txt"}, policy) is False


# ------------------------------------------------------------------ 入参 schema


class _CallableConnection:
    """只提供调用接口的连接替身：记录收到的参数并返回固定文本。"""

    def __init__(self) -> None:
        self.spec = MCPServerSpec(name="dbx", transport="stdio", command="python")
        self.calls: list[tuple[str, dict[str, object]]] = []

    def call_tool(self, name: str, arguments: dict[str, object]) -> CallToolResult:
        self.calls.append((name, arguments))
        return CallToolResult(content=[TextContent(type="text", text="ok")])


def test_zero_arg_input_schema_still_exposes_args() -> None:
    """零参工具只声明 ``{"type": "object"}`` 时，``.args`` 必须能取到空字典。

    回归点：dbx MCP server 的 ``dbx_list_connections`` 就是这样声明的
    （合法 JSON Schema，但不含 ``properties``）。``langchain_core`` 的
    ``BaseTool.args`` 对 dict 形态的 ``args_schema`` 直接取
    ``["properties"]``，缺键即 ``KeyError``——``/api/tools`` 会因此整个 500。
    """
    connection = _CallableConnection()
    schema: dict[str, object] = {"type": "object"}
    mcp_tool = Tool(name="list_connections", inputSchema=schema)
    # 连接替身没有真实会话：这里只验证 schema 补全与调用体传参
    tool = build_sync_tool("dbx", mcp_tool, connection)

    assert tool.args == {}
    assert tool.is_single_input is False
    # 补 properties 是浅拷贝，不改写 server 给的原始 schema
    assert schema == {"type": "object"}
    assert tool.invoke({}) == "ok"
    assert connection.calls == [("list_connections", {})]


def test_root_ref_input_schema_is_inlined() -> None:
    """顶层 ``$ref`` 把参数放进 ``$defs`` 时，内联后仍能列出参数。"""
    schema = {
        "$ref": "#/$defs/Args",
        "$defs": {
            "Args": {
                "type": "object",
                "properties": {"a": {"type": "string", "description": "第一个参数"}},
                "required": ["a"],
            }
        },
    }
    tool = build_sync_tool("dbx", Tool(name="echo", inputSchema=schema), _CallableConnection())

    assert list(tool.args) == ["a"]
    assert tool.args["a"]["description"] == "第一个参数"


def test_schema_with_properties_is_passed_through() -> None:
    """常规 schema 不被改写：参数、必填与描述原样保留。"""
    schema = {
        "type": "object",
        "properties": {"sql": {"type": "string", "description": "要执行的 SQL"}},
        "required": ["sql"],
    }
    tool = build_sync_tool("dbx", Tool(name="query", inputSchema=schema), _CallableConnection())

    assert tool.args == {"sql": {"type": "string", "description": "要执行的 SQL"}}
    assert tool.is_single_input is True
