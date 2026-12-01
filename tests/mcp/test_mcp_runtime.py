"""MCP 运行时测试：对着**真实**的 stdio MCP server 验证端到端行为。

这里启动的是 ``tests/fixtures/echo_mcp_server.py``（mcp SDK 的 FastMCP），
而不是 mock 的 session。原因：需要被证明的恰好是"mock 证明不了"的部分——
JSON-RPC 帧格式、initialize 顺序、子进程生命周期、以及最关键的
**同步执行链能不能调用异步传输**（LangChain 的 ``tool.invoke`` 走 ``_run``）。

每个用例独立启动 server（握手约 1–2 秒），换取用例之间的完全隔离：
``TOOL_REGISTRY`` 是进程级字典，共享运行时会互相污染。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from fiagent.config import Settings
from fiagent.mcp import MCPConfigError, reset_runtime, start_mcp_runtime
from fiagent.mcp.registry import MCPRuntime
from fiagent.tools import get_tools
from server import tools as tool_catalog

FIXTURE_SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "echo_mcp_server.py"


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    """每个用例前后都清空运行期注册，避免影响其它测试文件（如 total_count 断言）。"""
    reset_runtime()
    yield
    reset_runtime()


def _config(tmp_path: Path, servers: dict[str, object]) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"servers": servers}, ensure_ascii=False), encoding="utf-8")
    return path


def _echo_server(**overrides: object) -> dict[str, object]:
    """fixture server 的 stdio 配置（用当前解释器，保证路径一定存在）。"""
    server: dict[str, object] = {
        "command": sys.executable,
        "args": [str(FIXTURE_SERVER)],
    }
    server.update(overrides)
    return server


def _settings(tmp_path: Path, config_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        mcp_enabled=True,
        mcp_config_file=str(config_path),
        mcp_connect_timeout_seconds=30,
        mcp_tool_call_timeout_seconds=30,
        **overrides,
    )


def test_tools_are_registered_prefixed_and_callable_synchronously(tmp_path: Path) -> None:
    """工具名带前缀、进入注册表，且能被同步执行链真正调用。

    同步调用是本模块存在的理由：``langchain-mcp-adapters`` 原生工具只有 coroutine，
    直接挂到本仓库的同步执行链上会抛 NotImplementedError。
    """
    config = _config(tmp_path, {"echo": _echo_server()})
    start_mcp_runtime(_settings(tmp_path, config))

    names = [tool.name for tool in get_tools(_settings(tmp_path, config))]
    assert "mcp__echo__echo" in names
    assert "mcp__echo__add" in names
    # 内置工具没有被覆盖
    assert {"file_view", "text_search", "file_edit"} <= set(names)

    tools = {tool.name: tool for tool in get_tools(_settings(tmp_path, config))}
    assert tools["mcp__echo__add"].invoke({"a": 11, "b": 31}) == "42"
    assert tools["mcp__echo__echo"].invoke({"text": "你好 MCP"}) == "你好 MCP"


def test_tool_error_is_raised_as_tool_exception(tmp_path: Path) -> None:
    """server 报错（``isError=true``）转成 ToolException，由 ToolErrorMiddleware 兜住。

    不让它直接冒泡成运行失败：一次外部工具出错不应该终结整轮对话。
    """
    config = _config(tmp_path, {"echo": _echo_server()})
    start_mcp_runtime(_settings(tmp_path, config))

    tool = {tool.name: tool for tool in get_tools(_settings(tmp_path, config))}["mcp__echo__fail"]

    with pytest.raises(ToolException, match="故意失败"):
        tool.invoke({"reason": "故意失败"})


def test_approval_flag_is_per_server(tmp_path: Path) -> None:
    """``approval`` 按 server 生效：开启的进审批集合，关闭的不进。"""
    config = _config(
        tmp_path,
        {
            "strict": _echo_server(approval=True),
            "open": _echo_server(approval=False),
        },
    )
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    approval = runtime.approval_tools
    # strict 的**全部**工具（含资源读取工具）都进审批集合
    assert approval == {
        name for name in runtime.tool_names if name.startswith("mcp__strict__")
    }
    assert approval
    assert not {name for name in approval if name.startswith("mcp__open__")}


def test_approval_exclude_carves_out_listed_tools(tmp_path: Path) -> None:
    """``approval_exclude``：名单内工具不进审批集合，名单外工具照常挂起。

    dbx 工具分级的机制基础：server 整体要审批，但纯元数据读取类工具
    （list / describe）免审批，执行类（execute_*）保留审批。
    """
    config = _config(
        tmp_path,
        {"mixed": _echo_server(approval=True, approval_exclude=["echo"])},
    )
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    approval = runtime.approval_tools
    assert "mcp__mixed__echo" not in approval
    assert {"mcp__mixed__add", "mcp__mixed__fail"} <= approval

    # /api/tools 的摘要里能看到豁免名单，管理员不用反推
    entry = next(s for s in runtime.describe()["servers"] if s["name"] == "mixed")
    assert entry["approval_exclude"] == ["echo"]


def test_approval_exclude_defaults_to_empty_in_describe(tmp_path: Path) -> None:
    """未配置名单的 server，describe 里给空数组而不是缺字段。"""
    config = _config(tmp_path, {"strict": _echo_server(approval=True)})
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    entry = next(s for s in runtime.describe()["servers"] if s["name"] == "strict")
    assert entry["approval_exclude"] == []


def test_approval_tools_registered_from_config(tmp_path: Path) -> None:
    """``approval=true`` 的 server 工具进入审批集合；关闭运行时清空。"""
    config = _config(
        tmp_path,
        {"mixed": _echo_server(approval=True)},
    )
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    assert runtime.approval_tools
    assert all(name.startswith("mcp__mixed__") for name in runtime.approval_tools)

    runtime.close()
    assert runtime.approval_tools == frozenset()


def test_failed_server_is_skipped_and_others_stay_usable(tmp_path: Path) -> None:
    """单个 server 起不来只跳过它，其余工具照常可用（外部依赖不该放大成全站故障）。"""
    config = _config(
        tmp_path,
        {
            "broken": {"command": "definitely-not-a-real-binary-xyz"},
            "echo": _echo_server(),
        },
    )
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    # 不写死完整工具集：fixture server 的工具会随测试需求增减，
    # 这里要验证的是"坏 server 一个工具都没注册、好 server 正常注册"
    echo_tools = {name for name in runtime.tool_names if name.startswith("mcp__echo__")}
    assert {"mcp__echo__echo", "mcp__echo__add"} <= echo_tools
    assert not {name for name in runtime.tool_names if name.startswith("mcp__broken__")}
    servers = {item["name"]: item for item in tool_catalog.describe_tools(_settings(tmp_path, config))["mcp"]["servers"]}
    assert servers["broken"]["registered"] is False
    assert servers["broken"]["error"]
    assert servers["echo"]["registered"] is True


def test_close_unregisters_tools(tmp_path: Path) -> None:
    """关闭后注册表回到内置工具集合，测试与热重启都不会残留。"""
    config = _config(tmp_path, {"echo": _echo_server()})
    runtime = start_mcp_runtime(_settings(tmp_path, config))
    assert runtime.tool_names

    reset_runtime()

    names = {tool.name for tool in get_tools(_settings(tmp_path, config))}
    # shell 默认关闭（TOOL_ENABLE_SHELL=false），因此这里只断言"内置工具仍在、
    # MCP 工具已彻底摘除"，不把默认开关值写进断言。
    assert {"file_view", "text_search", "file_edit"} <= names
    assert not {name for name in names if name.startswith("mcp__")}


def test_disabled_mcp_needs_no_config(settings: Settings) -> None:
    """总开关关闭时既不读配置也不建线程（默认状态即"没有这个能力"）。"""
    runtime = start_mcp_runtime(settings)

    assert runtime.started
    assert runtime.tool_names == frozenset()
    assert runtime.describe() == {
        "enabled": False,
        "servers": [],
        "registered_count": 0,
        "tool_count": 0,
    }


def test_enabled_without_config_file_fails_fast(tmp_path: Path) -> None:
    """打开开关却没给配置文件属于部署错误，必须启动失败。"""
    with pytest.raises(MCPConfigError, match="MCP_CONFIG_FILE"):
        start_mcp_runtime(Settings(_env_file=None, mcp_enabled=True, mcp_config_file=""))


def test_describe_tools_marks_mcp_entries(tmp_path: Path) -> None:
    """工具清单要能区分内置与外部工具，并给出审批状态（面板只读展示）。"""
    config = _config(tmp_path, {"echo": _echo_server()})
    runtime = start_mcp_runtime(_settings(tmp_path, config))

    data = tool_catalog.describe_tools(_settings(tmp_path, config))
    entry = next(item for item in data["tools"] if item["name"] == "mcp__echo__echo")

    assert entry["source"] == "mcp"
    assert entry["server"] == "echo"
    assert entry["approval_required"] is True
    # MCP 工具没有对应的设置项，config_key 必须为空（前端据此不显示开关）
    assert entry["config_key"] is None
    assert data["mcp"]["registered_count"] == 1
    assert data["mcp"]["tool_count"] == len(runtime.tool_names)
    # 连接状态与代数随重连变化，面板据此判断"是否自愈过"
    assert data["mcp"]["servers"][0]["connection_state"] == "ready"
    assert data["mcp"]["servers"][0]["generation"] >= 1


def test_approval_true_interrupts_before_invoking_server(tmp_path: Path) -> None:
    """``approval=true`` 时图在调用外部工具前挂起，批准后才真正执行。

    这条用例证明的是"server 级审批开关"接进了 ``HumanInTheLoopMiddleware``：
    仅仅把工具名登记进 ``interrupt_on`` 不够，还要确认中断载荷里带的是 MCP 工具名，
    且恢复后走的是同一个会话。
    """
    from langgraph.types import Command

    from fiagent.orchestration.factory import build_agent
    from fiagent.guardrails.approval import build_decisions, extract_action_requests
    from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
    from tests.support import ScriptedChatModel

    config = _config(tmp_path, {"echo": _echo_server(approval=True)})
    settings = _settings(tmp_path, config)
    start_mcp_runtime(settings)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "mcp__echo__echo",
                        "args": {"text": "批准后可见"},
                        "id": "mcp1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="完成", id="a1"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-mcp-approval")
    run_config = {"configurable": context.configurable()}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "调用外部工具"}]},
        config=run_config,
        context=context,
    )
    interrupts = result.get("__interrupt__")
    assert interrupts, "approval=true 的 MCP 工具必须触发人工审批"
    requests = extract_action_requests(interrupts)
    assert requests and requests[0]["name"] == "mcp__echo__echo"

    resumed = agent.invoke(
        Command(resume=build_decisions([True])),
        config=run_config,
        context=context,
    )
    tool_messages = [message for message in resumed["messages"] if message.type == "tool"]
    assert tool_messages and tool_messages[0].content == "批准后可见"


def test_approval_false_executes_without_interrupt(tmp_path: Path) -> None:
    """``approval=false`` 的 server 直接执行，不打断对话。"""
    from fiagent.orchestration.factory import build_agent
    from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
    from tests.support import ScriptedChatModel

    config = _config(tmp_path, {"echo": _echo_server(approval=False)})
    settings = _settings(tmp_path, config)
    start_mcp_runtime(settings)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "mcp__echo__add",
                        "args": {"a": 2, "b": 5},
                        "id": "mcp2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="完成", id="a2"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-mcp-open")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "算一下"}]},
        config={"configurable": context.configurable()},
        context=context,
    )

    assert not result.get("__interrupt__")
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages and tool_messages[0].content == "7"


def test_app_registers_mcp_tools_and_releases_on_shutdown(tmp_path: Path) -> None:
    """Web 装配接的是同一份注册表，且关闭应用会释放 MCP 连接与注册。

    覆盖 ``server/app.py`` 的两处接入：``start_mcp_runtime`` 必须在 Agent 装配之前，
    lifespan 关闭时必须回收（否则退出后残留 stdio 子进程）。
    """
    from fiagent.orchestration.factory import build_agent
    from fiagent.orchestration.runtime import build_checkpointer
    from server.app import create_app
    from tests.support import ScriptedChatModel, api_client

    config = _config(tmp_path, {"echo": _echo_server()})
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
        mcp_enabled=True,
        mcp_config_file=str(config),
        mcp_connect_timeout_seconds=30,
        mcp_tool_call_timeout_seconds=30,
    )
    agent = build_agent(
        settings,
        model=ScriptedChatModel(script=[]),
        checkpointer=build_checkpointer(settings),
    )

    with api_client(create_app(settings, build_checkpointer(settings), agent=agent)) as client:
        data = client.get("/api/tools").json()
        names = {tool["name"] for tool in data["tools"]}
        assert "mcp__echo__echo" in names
        assert data["mcp"]["registered_count"] == 1

    # lifespan 关闭后工具已反注册（连接也由 on_shutdown 关掉）
    assert not {tool.name for tool in get_tools(settings) if tool.name.startswith("mcp__")}


def test_registry_rejects_name_conflicts(tmp_path: Path) -> None:
    """MCP 工具名撞上内置工具时拒绝注册，不允许静默覆盖安全实现。"""
    from fiagent.tools import TOOL_REGISTRY, register_tool

    config = _config(tmp_path, {"echo": _echo_server()})
    runtime: MCPRuntime = start_mcp_runtime(_settings(tmp_path, config))
    # 用一个与内置工具同名的注册尝试验证拦截（shell 默认未启用，但仍在注册表里）
    with pytest.raises(ValueError, match="工具名冲突"):
        register_tool("shell", TOOL_REGISTRY["shell"])
    assert runtime.tool_names  # 已有工具不受影响
