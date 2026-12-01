"""MCP 运行时：连接配置里的 server、把工具注册进工具注册表、维护生命周期。

三层职责分开：

* :mod:`fiagent.mcp.config` —— 磁盘配置 → 类型化规格（**配置错误在这里失败**）；
* :mod:`fiagent.mcp.connection` —— 单 server 的长连接、调用与自愈（**连接失败在这里降级**）；
* 本模块 —— 编排、注册、热刷新、健康检查（把两者接进 Agent 装配）。

**启动失败与降级的边界**（这是本模块最重要的约定）：

========================================  ==========================================
情况                                      处理
========================================  ==========================================
``MCP_ENABLED=false``                     完全不读配置，不建线程，不注册工具
配置了开关但没给配置文件                   抛 :class:`~agent.mcp.config.MCPConfigError`，
                                          进程起不来（配置缺失是部署错误）
配置文件语法/字段不合法                    同上
某个 server 命令不存在 / 握手超时           只跳过该 server，打 warning，其余照常可用
某个 server 握手成功但零工具               注册零个工具，打 warning
运行期 server 崩溃                         调用时自动重连一次（见 connection 模块）
运行期工具清单变化                         监听通知 → 后台刷新 → 注册表 diff
========================================  ==========================================

为什么连接失败不 fail fast：MCP server 多为外部进程或远程服务，可用性不由本服务
控制。一个 server 挂掉就让整个助手不可用，等于把外部依赖的稳定性放大成全站故障。
反过来，配置文件写错是**本服务的配置错误**，必须让它在启动时就暴露——
否则现象是"工具清单少了几项，没有报错"，只能靠人肉发现。

**全局单例**：``TOOL_REGISTRY`` 与 ``build_approval_middleware`` 都只拿 ``Settings``，
没有注入运行时的位置。因此本模块维护一个进程级单例，注册信息由它承载；
``close()`` 会把注册的工具全部摘掉，测试可以反复 start/stop。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

from ..config import Settings
from ..tools import register_tool, unregister_tool
from .config import MCPConfigError, MCPServerSpec, load_config
from .connection import ConnectionState, MCPServerConnection, MCPServerUnavailable
from .constants import qualified_tool_name
from .loop import AsyncLoopThread
from .tools import build_resource_tool, build_sync_tool

log = logging.getLogger(__name__)

#: "工具清单已变化"回调：装配层用它驱逐已缓存的 Agent 实例。
ToolsChangedHook = Callable[[], None]


@dataclass
class ServerState:
    """一个 server 的注册结果（供 ``/api/tools`` 展示与排查）。

    只记录**注册态**（工具是否已进注册表）。连接是否活着由
    :class:`~agent.mcp.connection.ConnectionState` 表达，两者是不同的概念：
    连接可以断开而工具仍在注册表里（下一次调用会自动重连），
    也可能连接就绪但一个工具都没注册。
    """

    name: str
    transport: str
    approval: bool
    #: 免审批的裸工具名集合（来自配置 ``approval_exclude``）。
    approval_exclude: frozenset[str] = frozenset()
    idempotency_arg: str | None = None
    retry: bool = False
    retry_tools: frozenset[str] = frozenset()
    retry_exclude: frozenset[str] = frozenset()
    registered: bool = True
    error: str | None = None
    tool_names: list[str] = field(default_factory=list)


class MCPRuntime:
    """MCP 工具的加载、刷新与生命周期。

    Args:
        settings: 配置对象（开关、配置文件路径、超时与结果长度上限）。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loop: AsyncLoopThread | None = None
        self._connections: dict[str, MCPServerConnection] = {}
        self._servers: dict[str, ServerState] = {}
        # 工具名 → server 名；close() 与 diff 都据此判断归属
        self._tool_owner: dict[str, str] = {}
        self._approval_tools: frozenset[str] = frozenset()
        self._non_retryable_tools: frozenset[str] = frozenset()
        self._started = False
        self._closed = threading.Event()

        # 热刷新串行执行：一次只处理一个 server 的清单，避免并发改注册表。
        # 不能在事件循环线程里跑——刷新要 submit 回同一个循环，同线程会死锁。
        self._executor: ThreadPoolExecutor | None = self._new_executor()
        self._tools_changed_hook: ToolsChangedHook | None = None
        self._health_thread: threading.Thread | None = None
        self._health_stop = threading.Event()

    @staticmethod
    def _new_executor() -> ThreadPoolExecutor:
        """刷新线程池（每次 start 重建，close 会销毁）。"""
        return ThreadPoolExecutor(max_workers=1, thread_name_prefix="mcp-refresh")

    # ------------------------------------------------------------------ 启动
    def start(self) -> None:
        """按配置加载并注册 MCP 工具；重复调用无副作用。"""
        if self._started:
            return
        self._started = True
        self._closed.clear()
        if self._executor is None:
            # close() 之后重新 start（测试与热重启场景）：线程池已销毁，需重建
            self._executor = self._new_executor()
        settings = self._settings
        if not settings.mcp_enabled:
            return
        config_file = (settings.mcp_config_file or "").strip()
        if not config_file:
            raise MCPConfigError(
                "MCP_ENABLED=true 但未配置 MCP_CONFIG_FILE；"
                "MCP 只支持开发者通过配置文件声明，运行期不提供页面配置"
            )

        config = load_config(config_file)
        if not config.enabled:
            log.info("MCP 配置 %s 的 enabled=false，跳过连接（可在页面上开启）", config_file)
            return
        specs = config.servers
        if not specs:
            log.warning("MCP 配置 %s 中没有任何启用的 server", config_file)
            return

        self._loop = AsyncLoopThread(name="mcp-loop")
        try:
            self._connect_all(specs)
            self._start_health_check()
        except BaseException:
            # 启动阶段半途失败：把已建立的连接与线程收干净再抛出
            self.close()
            self._started = False
            raise

    def _connect_all(self, specs: list[MCPServerSpec]) -> None:
        """并行握手所有 server，然后逐个注册工具。

        握手并行、注册串行：先让所有 server 的子进程/HTTP 连接同时起，
        总等待时间取决于最慢的一个而不是累加；注册只是内存操作，顺序无所谓。
        """
        assert self._loop is not None
        for spec in specs:
            connection = MCPServerConnection(
                spec,
                self._loop,
                connect_timeout=self._settings.mcp_connect_timeout_seconds,
                call_timeout=self._settings.mcp_tool_call_timeout_seconds,
                reconnect_cooldown=self._settings.mcp_reconnect_cooldown_seconds,
                retry_on_disconnect=self._settings.mcp_retry_on_disconnect,
                on_tools_changed=self._on_connection_changed,
            )
            self._connections[spec.name] = connection
            connection.begin()

        for spec in specs:
            connection = self._connections[spec.name]
            try:
                connection.wait_ready()
            except MCPServerUnavailable as exc:
                self._servers[spec.name] = ServerState(
                    name=spec.name,
                    transport=spec.transport,
                    approval=spec.approval,
                    approval_exclude=frozenset(spec.approval_exclude),
                    idempotency_arg=spec.idempotency_arg,
                    retry=spec.retry,
                    retry_tools=frozenset(spec.retry_tools),
                    retry_exclude=frozenset(spec.retry_exclude),
                    registered=False,
                    error=str(exc),
                )
                log.warning("MCP server %s 不可用，已跳过：%s", spec.name, exc)
                continue

            tool_names = self._apply_server_tools(spec, connection)
            self._servers[spec.name] = ServerState(
                name=spec.name,
                transport=spec.transport,
                approval=spec.approval,
                approval_exclude=frozenset(spec.approval_exclude),
                idempotency_arg=spec.idempotency_arg,
                retry=spec.retry,
                retry_tools=frozenset(spec.retry_tools),
                retry_exclude=frozenset(spec.retry_exclude),
                registered=True,
                tool_names=tool_names,
            )
            log.info(
                "MCP server %s 已连接（%s，%d 个工具，%s审批%s）",
                spec.name,
                spec.transport,
                len(tool_names),
                "需要" if spec.approval else "无需",
                f"，豁免 {len(spec.approval_exclude)} 个" if spec.approval_exclude else "",
            )

        self._rebuild_policy_sets()

    def _apply_server_tools(
        self, spec: MCPServerSpec, connection: MCPServerConnection
    ) -> list[str]:
        """把某个 server 当前的工具与资源注册进注册表，返回已注册的工具名。

        同时处理**新增、更新与移除**：热刷新与重连后清单都可能变化，
        只加不删会留下指向已消失工具的条目，模型调用时得到"工具不存在"。
        """
        desired: dict[str, BaseTool] = {}
        for mcp_tool in connection.tools:
            tool = build_sync_tool(
                spec.name,
                mcp_tool,
                connection,
                result_max_chars=self._settings.mcp_tool_result_max_chars,
            )
            desired[tool.name] = tool

        resources = connection.list_resources()
        if resources:
            resource_tool = build_resource_tool(
                spec.name,
                connection,
                resources,
                max_listed=self._settings.mcp_resource_max_listed,
                result_max_chars=self._settings.mcp_tool_result_max_chars,
            )
            desired[resource_tool.name] = resource_tool

        removed = [
            name
            for name, owner in self._tool_owner.items()
            if owner == spec.name and name not in desired
        ]
        for name in removed:
            unregister_tool(name)
            self._tool_owner.pop(name, None)

        for name, tool in desired.items():
            # replace=True：资源描述与 schema 都可能随 server 更新而变化
            register_tool(name, tool, replace=True)
            self._tool_owner[name] = spec.name

        if removed:
            log.info("MCP server %s 移除 %d 个已不存在的工具", spec.name, len(removed))
        return list(desired)

    def _rebuild_policy_sets(self) -> None:
        """按各 server 的配置重建三类策略集合。

        * ``_approval_tools``：``approval=true`` 的 server 的全部工具（含资源工具），
          减去该 server ``approval_exclude`` 名单里的免审批工具——名单只做减法，
          名单外与以后新增的工具仍需审批；
        * ``_non_retryable_tools``：不允许在传输层失败时重发的工具。判定顺序：
          服务端声明 ``idempotency_arg``（可去重）→ 全部可重试；
          ``retry=true`` → 全部可重试，再减去 ``retry_exclude``；
          ``retry_tools`` → 仅名单内可重试；其余一律不可重试。
        """
        approval: set[str] = set()
        non_retryable: set[str] = set()

        # 按 owner 先分一次组：避免每个 server 都全量扫一遍工具归属表。
        owned_by_server: dict[str, set[str]] = {}
        for name, owner in self._tool_owner.items():
            owned_by_server.setdefault(owner, set()).add(name)
        for state in self._servers.values():
            if not state.registered:
                continue
            owned = owned_by_server.get(state.name, set())
            if state.approval:
                # 名单配置的是 server 视角的裸工具名，转成对外全名后再做减法；
                # qualified_tool_name 是纯函数，超长截断规则与注册时一致。
                excluded = {qualified_tool_name(state.name, bare) for bare in state.approval_exclude}
                approval.update(owned - excluded)

            retryable: set[str] = set()
            if state.idempotency_arg is not None:
                # 服务端认幂等键：重发由服务端去重，全部工具可重试。
                retryable.update(owned)
            elif state.retry:
                excluded = {qualified_tool_name(state.name, bare) for bare in state.retry_exclude}
                retryable.update(owned - excluded)
            else:
                retryable.update(
                    qualified_tool_name(state.name, bare) for bare in state.retry_tools
                )
            non_retryable.update(owned - retryable)

        self._approval_tools = frozenset(approval)
        self._non_retryable_tools = frozenset(non_retryable)

    # ------------------------------------------------------------------ 热刷新
    def set_tools_changed_callback(self, hook: ToolsChangedHook | None) -> None:
        """注册"工具清单变化"回调。

        由装配层绑定到 ``ModelRegistry.evict_all``：``build_agent`` 在装配时把工具
        列表固化进图，只更新注册表的话，``/api/tools`` 会显示新工具而对话里调不到。
        """
        self._tools_changed_hook = hook

    def _on_connection_changed(self, connection: MCPServerConnection) -> None:
        """连接层回调（可能在事件循环线程里执行）：只投递，不做耗时操作。"""
        if self._closed.is_set():
            return
        executor = self._executor
        if executor is None:
            return
        try:
            executor.submit(self._refresh_server, connection)
        except RuntimeError:  # pragma: no cover - 关闭竞态
            pass

    def _refresh_server(self, connection: MCPServerConnection) -> None:
        """重新拉取单个 server 的清单并 diff 注册表（刷新线程执行）。"""
        if self._closed.is_set():
            return
        spec = connection.spec
        before = {name for name, owner in self._tool_owner.items() if owner == spec.name}
        try:
            connection.refresh_tools()
            names = self._apply_server_tools(spec, connection)
        except Exception as exc:  # noqa: BLE001 - 刷新失败不能影响已注册的工具
            log.warning("MCP server %s 工具清单刷新失败：%s", spec.name, exc)
            return

        state = self._servers.get(spec.name)
        if state is not None:
            state.tool_names = names
            state.registered = True
            state.error = None
        self._rebuild_policy_sets()

        if set(names) != before:
            log.info("MCP server %s 工具清单已更新（%d 个）", spec.name, len(names))
            self._notify_tools_changed()

    # ------------------------------------------------------------------ 健康检查
    def _start_health_check(self) -> None:
        """按配置启动周期 ping（``MCP_HEALTH_CHECK_SECONDS<=0`` 时不启动）。"""
        interval = self._settings.mcp_health_check_seconds
        if interval <= 0:
            return
        self._health_stop.clear()

        def _loop() -> None:
            while not self._health_stop.wait(interval):
                for connection in list(self._connections.values()):
                    if self._closed.is_set():
                        return
                    if connection.state is not ConnectionState.READY:
                        continue
                    try:
                        connection.ping()
                    except Exception as exc:  # noqa: BLE001 - 失效标记由 ping 内部完成
                        log.debug("MCP server %s 健康检查失败：%s", connection.spec.name, exc)

        self._health_thread = threading.Thread(
            target=_loop, name="mcp-health", daemon=True
        )
        self._health_thread.start()

    # ------------------------------------------------------------------ 查询
    @property
    def started(self) -> bool:
        return self._started

    @property
    def approval_tools(self) -> frozenset[str]:
        """需要人工审批的 MCP 工具名（未启动时为空集）。"""
        return self._approval_tools

    @property
    def non_retryable_tools(self) -> frozenset[str]:
        """不允许在传输层失败时重发的 MCP 工具名。

        判定依据是"重发是否可能产生第二次副作用"，不是"服务端是否支持幂等键"：
        只读工具即使没有幂等键也可以重发；写类工具即使声明了幂等键，也只有在
        服务端确实按该键去重时才可重试。
        """
        return self._non_retryable_tools

    @property
    def tool_names(self) -> frozenset[str]:
        """本次启动注册的 MCP 工具名。"""
        return frozenset(self._tool_owner)

    def owner_of(self, tool_name: str) -> str | None:
        """工具名 → server 名；非 MCP 工具返回 ``None``。"""
        return self._tool_owner.get(tool_name)

    def describe(self) -> dict[str, Any]:
        """``/api/tools`` 用的 MCP 摘要。"""
        servers: list[dict[str, Any]] = []
        for name, state in self._servers.items():
            connection = self._connections.get(name)
            servers.append(
                {
                    "name": name,
                    "transport": state.transport,
                    "approval": state.approval,
                    "approval_exclude": sorted(state.approval_exclude),
                    "retry": state.retry,
                    "retry_tools": sorted(state.retry_tools),
                    "retry_exclude": sorted(state.retry_exclude),
                    "registered": state.registered,
                    "connection_state": (
                        connection.state.value if connection is not None else "unknown"
                    ),
                    "generation": connection.generation if connection is not None else 0,
                    "tool_count": len(state.tool_names),
                    "error": state.error
                    or (connection.last_error if connection is not None else None),
                }
            )
        return {
            "enabled": bool(self._settings.mcp_enabled),
            "servers": servers,
            "registered_count": sum(1 for item in servers if item["registered"]),
            "tool_count": len(self._tool_owner),
        }

    # ------------------------------------------------------------------ 热应用
    def reload(self) -> None:
        """重新读取配置文件并应用（页面保存后调用）。

        与 :meth:`start` 的区别：保留事件循环、刷新线程池与
        ``tools_changed_hook``——后者绑定的是 ``ModelRegistry.evict_all``，
        若走 start/close 换实例，装配层还得重新绑定，容易漏。

        连接全部重建：删掉一个 server、改 ``command``、改 ``approval`` 都要生效，
        增量比对代码量不小于整体重建，而重建的正确性更容易保证。
        代价是保存瞬间正在执行的工具调用会失败——这是配置变更的既定影响。

        Raises:
            MCPConfigError: 新配置不合法（调用方应拒绝保存，不应先落盘）。
        """
        if not self._started:
            raise MCPConfigError("MCP 运行时未启动，无法应用配置")

        self._health_stop.set()
        health = self._health_thread
        self._health_thread = None
        if health is not None and health.is_alive():
            health.join(2)

        self._teardown_connections()

        settings = self._settings
        config_file = (settings.mcp_config_file or "").strip()
        if not settings.mcp_enabled or not config_file:
            self._notify_tools_changed()
            return

        config = load_config(config_file)
        if not config.enabled or not config.servers:
            log.info("MCP 配置 %s 未启用或没有 server，已关闭全部连接", config_file)
            self._notify_tools_changed()
            return

        if self._loop is None:
            self._loop = AsyncLoopThread(name="mcp-loop")
        self._connect_all(config.servers)
        self._start_health_check()
        self._notify_tools_changed()
        log.info("MCP 配置已应用：%d 个 server", len(config.servers))

    def _teardown_connections(self) -> None:
        """反注册全部 MCP 工具并关闭连接（不碰事件循环与线程池）。"""
        for tool_name in list(self._tool_owner):
            unregister_tool(tool_name)
        self._tool_owner.clear()
        self._approval_tools = frozenset()
        self._non_retryable_tools = frozenset()
        for connection in self._connections.values():
            try:
                connection.stop()
            except Exception as exc:  # noqa: BLE001 - 关闭失败只影响退出速度
                log.warning("关闭 MCP server %s 失败：%s", connection.spec.name, exc)
        self._connections.clear()
        self._servers.clear()

    def _notify_tools_changed(self) -> None:
        """通知装配层工具清单变化（驱逐已缓存的 Agent）。"""
        hook = self._tools_changed_hook
        if hook is None:
            return
        try:
            hook()
        except Exception as exc:  # noqa: BLE001 - 回调失败不能影响业务
            log.warning("工具清单变化后回调失败：%s", exc)

    # ------------------------------------------------------------------ 关闭
    def close(self) -> None:
        """反注册工具并关闭所有连接；重复调用无副作用。"""
        self._closed.set()
        self._health_stop.set()
        health = self._health_thread
        self._health_thread = None
        if health is not None and health.is_alive():
            health.join(2)

        self._teardown_connections()

        loop = self._loop
        self._loop = None
        if loop is not None:
            loop.close()
        executor = self._executor
        self._executor = None
        if executor is not None:
            # wait=False：不阻塞退出；cancel_futures=True：丢弃还没开始跑的刷新任务，
            # 避免退出时还去拉起子进程
            executor.shutdown(wait=False, cancel_futures=True)
        self._started = False


# ---------------------------------------------------------------------- 单例
_CURRENT: MCPRuntime | None = None
_LOCK = threading.Lock()


def start_mcp_runtime(settings: Settings) -> MCPRuntime:
    """启动进程级 MCP 运行时（幂等：重复调用会先关闭旧实例）。

    Raises:
        MCPConfigError: 开关打开但配置缺失/不合法（调用方应让启动失败）。
    """
    global _CURRENT
    with _LOCK:
        if _CURRENT is not None:
            _CURRENT.close()
        runtime = MCPRuntime(settings)
        runtime.start()
        _CURRENT = runtime
        return runtime


def current_runtime() -> MCPRuntime | None:
    """取当前运行时；未启动时返回 ``None``。"""
    return _CURRENT


def approval_required_tools() -> frozenset[str]:
    """需要人工审批的 MCP 工具名（供 approval 中间件装配时读取）。"""
    runtime = _CURRENT
    return runtime.approval_tools if runtime is not None else frozenset()


def non_retryable_tools() -> frozenset[str]:
    """不允许重试的 MCP 工具名（供重试中间件读取）。

    每次调用都读当前运行时，不在装配时快照：MCP 工具清单会热刷新，
    快照会让新增的写类工具在刷新后短暂进入可重试集合。
    未启用 MCP 时返回空集，不影响内置工具。
    """
    runtime = _CURRENT
    return runtime.non_retryable_tools if runtime is not None else frozenset()


def describe_mcp() -> dict[str, Any]:
    """``/api/tools`` 的 MCP 段；未启用时给出空结构而不是 ``None``。"""
    runtime = _CURRENT
    if runtime is None:
        return {"enabled": False, "servers": [], "registered_count": 0, "tool_count": 0}
    return runtime.describe()


def reset_runtime() -> None:
    """关闭并清空单例（测试用；生产不调用）。"""
    global _CURRENT
    with _LOCK:
        if _CURRENT is not None:
            _CURRENT.close()
        _CURRENT = None


__all__ = [
    "MCPRuntime",
    "ServerState",
    "approval_required_tools",
    "non_retryable_tools",
    "current_runtime",
    "describe_mcp",
    "reset_runtime",
    "start_mcp_runtime",
]
