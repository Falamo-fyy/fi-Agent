"""工具清单（server.tools / GET /api/tools）测试。

保证抽屉里展示的就是 ``build_agent`` 真正装配的那批工具：启用状态、
参数 schema、配置项与编排 / 策略标志都随配置变化，但不在这里重复开关逻辑。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.tools import StructuredTool

from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from fiagent.tools import TOOL_REGISTRY
from server import tools as tool_catalog
from server.app import create_app


def _settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
        **overrides,
    )


def _client(tmp_path: Path, settings: Settings) -> TestClient:
    from fiagent.orchestration.factory import build_agent
    from tests.support import ScriptedChatModel, api_client

    checkpointer = build_checkpointer(settings)
    agent = build_agent(settings, model=ScriptedChatModel(script=[]), checkpointer=build_checkpointer(settings))
    return api_client(create_app(settings, checkpointer, agent=agent))


def test_describe_tools_uses_real_enable_flags(settings: Settings) -> None:
    """默认配置：shell 与经营统计回调工具关闭，其余五个启用；未启用的工具仍在清单里。"""
    data = tool_catalog.describe_tools(settings)

    assert data["total_count"] == 6
    assert data["enabled_count"] == 5
    names = [tool["name"] for tool in data["tools"]]
    assert names == [
        "file_view",
        "text_search",
        "file_edit",
        "shell",
        "skill_read",
        "ask_user",
    ]
    states = {tool["name"]: tool["enabled"] for tool in data["tools"]}
    assert states == {
        "file_view": True,
        "text_search": True,
        "file_edit": True,
        "shell": False,
        "skill_read": True,
        "ask_user": True,
    }
    assert all(tool["description"] for tool in data["tools"])
    assert all(tool["config_key"] for tool in data["tools"])


def test_tool_args_capture_required_default_and_enum(settings: Settings) -> None:
    """参数 schema：必填 / 默认值 / 枚举都来自 @tool 的真实签名。"""
    by_name = {tool["name"]: tool for tool in tool_catalog.describe_tools(settings)["tools"]}

    view_args = by_name["file_view"]["args"]
    assert [arg["name"] for arg in view_args] == ["path", "offset", "limit"]
    assert view_args[0]["required"] is True
    assert view_args[0]["type"] == "string"
    assert view_args[1]["required"] is False
    assert view_args[1]["type"] == "integer"
    assert view_args[1]["default"] == "0"
    # Optional[int] 在 schema 里是 anyOf[integer, null]：展示层取 integer 而非 any。
    assert view_args[2]["type"] == "integer"
    assert view_args[2]["default"] == "null"

    edit_args = {arg["name"]: arg for arg in by_name["file_edit"]["args"]}
    assert edit_args["path"]["required"] is True
    assert edit_args["confirm"]["required"] is False
    assert edit_args["confirm"]["default"] == "false"

    search_args = {arg["name"]: arg for arg in by_name["text_search"]["args"]}
    assert search_args["mode"]["default"] == '"content"'
    assert search_args["mode"]["enum"] == ["content", "filename"]


def test_config_overrides_reflected(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        tool_enable_shell=True,
        tool_enable_file_view=False,
        middleware_enable_tool_policy=False,
    )
    data = tool_catalog.describe_tools(settings)

    states = {tool["name"]: tool["enabled"] for tool in data["tools"]}
    assert states["shell"] is True and states["file_view"] is False
    assert data["enabled_count"] == 5
    view = next(tool for tool in data["tools"] if tool["name"] == "file_view")
    assert view["config_key"] == "TOOL_ENABLE_FILE_VIEW"
    assert data["policy_enabled"] is False


def test_api_tools_endpoint(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = _client(tmp_path, settings)

    response = client.get("/api/tools")
    assert response.status_code == 200
    data = response.json()
    assert data["total_count"] == 6
    assert data["enabled_count"] == 5
    assert data["tools"][0]["name"] == "file_view"


def test_tool_without_properties_does_not_break_catalog(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """入参 schema 缺 ``properties`` 的工具只展示为空参数，不能让整个接口失败。

    回归点：MCP server 的零参工具常声明 ``{"type": "object"}``，
    ``BaseTool.args`` 取 ``["properties"]`` 会抛 ``KeyError``，进而使
    ``GET /api/tools`` 返回 500（清单是"一次取全部"，一条坏数据拖垮整页）。
    """
    broken = StructuredTool(
        name="mcp__dbx__list_connections",
        description="列出数据库连接",
        args_schema={"type": "object"},
        func=lambda: "ok",
    )
    monkeypatch.setitem(TOOL_REGISTRY, broken.name, broken)

    data = tool_catalog.describe_tools(settings)

    entry = next(tool for tool in data["tools"] if tool["name"] == broken.name)
    assert entry["args"] == []
    assert entry["source"] == "builtin"
    # 其余工具的参数不受影响
    view = next(tool for tool in data["tools"] if tool["name"] == "file_view")
    assert [arg["name"] for arg in view["args"]] == ["path", "offset", "limit"]
