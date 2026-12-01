"""MCP 配置读写测试：校验、原子落盘、热应用、接口往返。

重点验证三条"出错就会很难查"的性质：

1. **先校验后落盘**：坏配置不能写到磁盘上，否则下次启动直接起不来；
2. **保存即生效**：改 approval / 关开关要立刻反映到工具注册表与审批集合；
3. **接口只做读写**：不做角色判断（角色边界在上游网关），因此这里只验证契约。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from fiagent.config import Settings
from fiagent.mcp import reset_runtime, start_mcp_runtime
from fiagent.mcp.config import MCPConfigError
from fiagent.tools import get_tools
from server import mcp_admin

FIXTURE_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "echo_mcp_server.py"


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    reset_runtime()
    yield
    reset_runtime()


def _document(*, enabled: bool = True, approval: bool = False) -> dict:
    return {
        "enabled": enabled,
        "servers": {
            "echo": {
                "command": sys_executable(),
                "args": [str(FIXTURE_SERVER)],
                "approval": approval,
            }
        },
    }


def sys_executable() -> str:
    """fixture server 用当前解释器启动（路径一定存在）。"""
    import sys

    return sys.executable


def _settings(tmp_path: Path, *, write_file: bool = True, **overrides) -> Settings:
    config = tmp_path / "mcp.servers.json"
    if write_file:
        config.write_text(json.dumps(_document()), encoding="utf-8")
    return Settings(
        _env_file=None,
        mcp_enabled=True,
        mcp_config_file=str(config),
        mcp_connect_timeout_seconds=30,
        mcp_tool_call_timeout_seconds=20,
        **overrides,
    )


def test_read_config_returns_template_when_file_absent(tmp_path: Path) -> None:
    """首次打开页面时没有配置文件：给空模板而不是报错。"""
    settings = _settings(tmp_path, write_file=False)

    data = mcp_admin.read_config(settings)

    assert data["config"] == mcp_admin.EMPTY_CONFIG
    assert data["config"]["enabled"] is False
    assert data["deployment_enabled"] is True


def test_read_config_defaults_enabled_to_true(tmp_path: Path) -> None:
    """文件里没写 enabled 时按 true 返回：与运行时解析一致，避免页面开关显示错。"""
    settings = _settings(tmp_path, write_file=False)
    Path(settings.mcp_config_file).write_text('{"servers": {}}', encoding="utf-8")

    data = mcp_admin.read_config(settings)

    assert data["config"]["enabled"] is True


def test_read_config_rejects_broken_json(tmp_path: Path) -> None:
    """文件被手工改坏时要报错，而不是静默返回空配置。"""
    settings = _settings(tmp_path, write_file=False)
    Path(settings.mcp_config_file).write_text("{broken", encoding="utf-8")

    with pytest.raises(MCPConfigError, match="不是合法 JSON"):
        mcp_admin.read_config(settings)


def test_save_config_applies_immediately(tmp_path: Path) -> None:
    """保存后 approval 立刻生效：新增的审批项不需要重启进程。"""
    settings = _settings(tmp_path)
    runtime = start_mcp_runtime(settings)
    assert runtime.approval_tools == frozenset()

    data = mcp_admin.save_config(settings, _document(approval=True))

    assert data["config"]["servers"]["echo"]["approval"] is True
    assert runtime.approval_tools
    assert all(name.startswith("mcp__echo__") for name in runtime.approval_tools)


def test_invalid_config_keeps_disk_and_runtime_untouched(tmp_path: Path) -> None:
    """非法配置必须被拦住：磁盘保持原样，运行时继续用旧配置。"""
    settings = _settings(tmp_path)
    runtime = start_mcp_runtime(settings)
    path = Path(settings.mcp_config_file)
    before = path.read_text(encoding="utf-8")
    tools_before = {tool.name for tool in get_tools(settings) if tool.name.startswith("mcp__")}

    with pytest.raises(MCPConfigError):
        mcp_admin.save_config(settings, {"servers": {"bad": {"transport": "websocket"}}})

    assert path.read_text(encoding="utf-8") == before
    assert {tool.name for tool in get_tools(settings) if tool.name.startswith("mcp__")} == tools_before
    # 临时文件不能残留
    assert not list(path.parent.glob("*.tmp"))
    assert runtime.tool_names == tools_before


def test_disabled_document_unregisters_all_tools(tmp_path: Path) -> None:
    """文档级 enabled=false 是"临时停用"，工具从注册表摘掉但配置保留。"""
    settings = _settings(tmp_path)
    runtime = start_mcp_runtime(settings)
    assert runtime.tool_names

    mcp_admin.save_config(settings, _document(enabled=False))

    assert not [tool for tool in get_tools(settings) if tool.name.startswith("mcp__")]
    assert runtime.tool_names == frozenset()
    # 配置原文仍在（下次开启不需要重新填）
    saved = json.loads(Path(settings.mcp_config_file).read_text(encoding="utf-8"))
    assert saved["servers"]["echo"]["command"]


def test_http_endpoints_roundtrip(tmp_path: Path) -> None:
    """GET/PUT 走同一份配置：页面读到的就是实际生效的内容。"""
    from fiagent.orchestration.factory import build_agent
    from fiagent.orchestration.runtime import build_checkpointer
    from server.app import create_app
    from tests.support import ScriptedChatModel, api_client

    settings = _settings(tmp_path, agent_shared_secret=None)
    settings = settings.model_copy(
        update={
            "workspace_root": tmp_path,
            "checkpointer_type": "memory",
            "web_sessions_path": tmp_path / "sessions.json",
            "web_frontend_dist": tmp_path / "no-dist",
            "agent_state_root": tmp_path / "state",
        }
    )
    agent = build_agent(
        settings, model=ScriptedChatModel(script=[]), checkpointer=build_checkpointer(settings)
    )

    with api_client(create_app(settings, build_checkpointer(settings), agent=agent)) as client:
        first = client.get("/api/mcp-servers")
        assert first.status_code == 200
        assert first.json()["config"]["enabled"] is True

        saved = client.put("/api/mcp-servers", json=_document(enabled=False))
        assert saved.status_code == 200
        assert saved.json()["config"]["enabled"] is False

        again = client.get("/api/mcp-servers").json()
        assert again["config"]["enabled"] is False

        bad = client.put("/api/mcp-servers", json={"servers": {"x": {"transport": "ws"}}})
        assert bad.status_code == 400
        assert "transport" in bad.json()["detail"]
