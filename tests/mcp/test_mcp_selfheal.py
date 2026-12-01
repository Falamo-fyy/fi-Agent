"""MCP 自愈能力测试：断线重连、清单热刷新、资源读取。

这些能力都有"看起来接好了、实际没生效"的风险，因此全部对着真实 stdio server 验证：

* 重连：``crash`` 工具用 ``os._exit`` 直接杀进程（与真实崩溃形态一致），
  之后必须能恢复调用——只 mock 一个抛异常的 session 证明不了子进程会被回收重拉。
* 热刷新：``add_dynamic`` 在运行期新增工具并发送 ``notifications/tools/list_changed``，
  断言注册表出现新工具**且**驱逐回调被触发（否则对话里仍调不到）。
* 资源：``memo://welcome`` 是真实资源，读取结果要能渲染成文本。
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from typing import Any

import pytest
from langchain_core.tools import ToolException

from fiagent.config import Settings
from fiagent.mcp import reset_runtime, start_mcp_runtime
from fiagent.mcp.config import MCPServerSpec
from fiagent.mcp.connection import ConnectionState, MCPServerConnection, MCPServerUnavailable
from fiagent.mcp.loop import AsyncLoopThread
from fiagent.tools import get_tools
from server import tools as tool_catalog

FIXTURE_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "echo_mcp_server.py"


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    reset_runtime()
    yield
    reset_runtime()


def _config(tmp_path: Path, **server_overrides: object) -> Path:
    server: dict[str, object] = {
        "command": sys.executable,
        "args": [str(FIXTURE_SERVER)],
        "approval": False,
    }
    server.update(server_overrides)
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"servers": {"echo": server}}, ensure_ascii=False), encoding="utf-8")
    return path


def _settings(tmp_path: Path, config: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        mcp_enabled=True,
        mcp_config_file=str(config),
        mcp_connect_timeout_seconds=30,
        mcp_tool_call_timeout_seconds=20,
        mcp_reconnect_cooldown_seconds=0,
        **overrides,
    )


def _tool_map(settings: Settings) -> dict[str, Any]:
    return {tool.name: tool for tool in get_tools(settings)}


def _wait_for(predicate, timeout: float = 10.0, interval: float = 0.1) -> bool:
    """轮询等待异步刷新完成（刷新在独立线程里跑，没有可等待的句柄）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def test_resource_tool_reads_and_lists_uris(tmp_path: Path) -> None:
    """声明了 resources 能力的 server 会多一个读取工具，描述里带上可用 URI。"""
    settings = _settings(tmp_path, _config(tmp_path))
    start_mcp_runtime(settings)

    tool = _tool_map(settings)["mcp__echo__read_resource"]

    assert "memo://welcome" in tool.description
    assert tool.invoke({"uri": "memo://welcome"}) == "资源内容：欢迎使用 MCP。"


def test_resource_tool_reports_missing_uri_as_tool_error(tmp_path: Path) -> None:
    """读不存在的资源应转成工具错误，而不是让整轮运行失败。"""
    settings = _settings(tmp_path, _config(tmp_path))
    start_mcp_runtime(settings)

    tool = _tool_map(settings)["mcp__echo__read_resource"]

    with pytest.raises(ToolException):
        tool.invoke({"uri": "memo://absent"})


def test_tool_list_changed_refreshes_registry_and_evicts_agents(tmp_path: Path) -> None:
    """运行期新增工具后：注册表出现新工具，且驱逐回调被调用。

    驱逐是必需的一半：``build_agent`` 装配时固定工具列表，不驱逐已缓存的 Agent，
    新工具只会出现在 ``/api/tools`` 里，对话中仍然调不到。
    """
    settings = _settings(tmp_path, _config(tmp_path))
    runtime = start_mcp_runtime(settings)
    evictions: list[str] = []
    runtime.set_tools_changed_callback(lambda: evictions.append("evicted"))

    assert "mcp__echo__fresh" not in _tool_map(settings)
    _tool_map(settings)["mcp__echo__add_dynamic"].invoke({"name": "fresh"})

    assert _wait_for(lambda: "mcp__echo__fresh" in _tool_map(settings))
    assert evictions == ["evicted"]
    assert _tool_map(settings)["mcp__echo__fresh"].invoke({}) == "dynamic:fresh"


def test_crash_is_recovered_on_next_call(tmp_path: Path) -> None:
    """server 崩溃后：当前调用失败，下一次工具调用自动重连并成功。

    默认**不重试**当前调用——MCP 的 tools/call 不保证幂等，若工具已执行完而响应
    丢失，重试会让写类工具执行两次。这里用 ``generation`` 锁住这条语义：
    崩溃本身不重建连接，只有下一次调用才重建。
    """
    settings = _settings(tmp_path, _config(tmp_path))
    start_mcp_runtime(settings)
    before = tool_catalog.describe_tools(settings)["mcp"]["servers"][0]["generation"]
    tools = _tool_map(settings)

    with pytest.raises(ToolException, match="crash"):
        tools["mcp__echo__crash"].invoke({})

    # 崩溃后只是标记断开，不重建（重试开关默认关闭）
    after_crash = tool_catalog.describe_tools(settings)["mcp"]["servers"][0]["generation"]
    assert after_crash == before

    # 下一次调用触发重连：拿到的是新进程
    recovered = _tool_map(settings)["mcp__echo__echo"].invoke({"text": "重连后可用"})
    assert recovered == "重连后可用"

    server = tool_catalog.describe_tools(settings)["mcp"]["servers"][0]
    assert server["connection_state"] == "ready"
    # 代数增加说明确实重建过连接，而不是复用了旧会话
    assert server["generation"] > before


def test_reconnect_failure_sets_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """重连失败后进入冷却窗口：短时间内反复调用不会每次重启子进程。

    没有冷却时，一个确定起不来的 server 会被每个请求重启一次，很快耗尽进程句柄。
    这里直接把 ``begin`` 置为空操作来制造"重连必然失败"，避免依赖真实环境故障。
    """
    spec = MCPServerSpec(
        name="echo",
        transport="stdio",
        command=sys.executable,
        args=(str(FIXTURE_SERVER),),
    )
    loop = AsyncLoopThread()
    connection = MCPServerConnection(
        spec,
        loop,
        connect_timeout=20,
        call_timeout=20,
        reconnect_cooldown=60,
    )
    try:
        connection.start()

        # 让重连无法建立：不投递协程，只重置就绪标志 → wait 超时 → 记录冷却
        def _noop_begin() -> None:
            connection._ready.clear()  # noqa: SLF001 - 模拟"投递失败"

        monkeypatch.setattr(connection, "begin", _noop_begin)
        # 只缩短"重连等待"：首次握手需要拉起 Python 子进程，不能压到 1 秒以内
        connection._connect_timeout = 0.3
        with connection._mutex:  # noqa: SLF001 - 构造"已断线"的初始状态
            connection._state = ConnectionState.DISCONNECTED

        with pytest.raises(MCPServerUnavailable, match="重连失败"):
            connection._ensure_ready()  # noqa: SLF001
        # 第二次调用命中冷却，且不会再次尝试启动子进程
        with pytest.raises(MCPServerUnavailable, match="冷却"):
            connection._ensure_ready()  # noqa: SLF001
    finally:
        connection.stop()
        loop.close()


def test_cli_registers_mcp_before_building_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI 入口必须在 ``build_agent`` 之前启动 MCP，退出时释放。

    顺序错了不会报错，只会表现为"命令行里用不到 MCP 工具"——
    ``build_agent`` 在装配时固定工具列表，之后再注册就看不到了。
    """
    from fiagent import main as cli

    config = _config(tmp_path)
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        mcp_enabled=True,
        mcp_config_file=str(config),
        mcp_connect_timeout_seconds=30,
        mcp_tool_call_timeout_seconds=20,
    )
    seen: dict[str, set[str]] = {}
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _settings: None)

    def _fake_build(settings_arg, **_kwargs):
        seen["tools"] = {tool.name for tool in get_tools(settings_arg)}
        return object()

    monkeypatch.setattr(cli, "build_agent", _fake_build)
    monkeypatch.setattr(cli, "run_once", lambda *_args, **_kwargs: 0)

    assert cli.main(["随便问一句"]) == 0

    assert "mcp__echo__echo" in seen["tools"]
    # finally 里关闭：子进程与注册都要回收
    assert not {tool.name for tool in get_tools(settings) if tool.name.startswith("mcp__")}


def test_health_check_detects_silently_dead_server(tmp_path: Path) -> None:
    """连接"看起来正常"但进程已死时，周期 ping 会发现并标记为不可用。

    与 crash 的区别：crash 在调用期间断开，客户端立即知道；
    这里进程在调用返回之后才退出，只有健康检查能发现，随后下一次调用触发重连。
    """
    from fiagent.mcp.registry import MCPRuntime

    settings = _settings(tmp_path, _config(tmp_path), mcp_health_check_seconds=0.2)
    runtime = MCPRuntime(settings)
    runtime.start()
    try:
        connection = runtime._connections["echo"]  # noqa: SLF001 - 断言连接内部状态
        tools = {tool.name: tool for tool in get_tools(settings)}
        # 本次调用正常返回，连接保持 ready；进程在 0.3s 后自行退出
        assert tools["mcp__echo__suicide_after"].invoke({"delay": 0.3}) == "scheduled:0.3"
        assert _wait_for(lambda: connection.state.value != "ready", timeout=10.0)
        # 下一次调用仍能恢复
        recovered = _tool_map(settings)["mcp__echo__echo"].invoke({"text": "健康检查后恢复"})
        assert recovered == "健康检查后恢复"
    finally:
        runtime.close()
