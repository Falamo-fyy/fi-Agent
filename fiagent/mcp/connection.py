"""单个 MCP server 的长连接：握手、调用、断线重连、关闭。

## 连接的生命周期

一个连接是**进程级**的，不是请求级：启动时完成 ``initialize`` 与 ``tools/list``，
之后所有 ``tools/call`` 复用同一个 :class:`~mcp.ClientSession`；进程退出时统一关闭。
每次调用都新建连接会让有状态的 server（浏览器自动化、数据库连接池）丢上下文，
且每次握手多花数百毫秒。

## 断线重连

MCP server 是外部进程或远程服务，崩溃不由本进程控制。这里不做"崩溃即失败"，
而是**惰性重连**：调用出错时把连接标记为不可用，同一轮内重建一次再重试；
重建也失败才把错误抛给工具层（由 ``ToolErrorMiddleware`` 转成模型可见的错误）。

选择惰性而不是"后台常驻探活"的原因：

* 工具调用本身就是最好的探活，后台 ping 只会多一条出错通道；
* 常驻探活需要额外的线程与失败计数，而收益仅是"更早发现"，用户感知不到；
* 需要主动探测时用 ``MCP_HEALTH_CHECK_SECONDS`` 显式打开（见 registry）。

重连有**冷却窗口**：连续失败时每次调用都重启子进程会形成重连风暴
（每个请求拉起一个进程，很快耗尽句柄）。冷却窗口内直接返回错误。

## 关闭顺序

先置停止事件让协程走完 ``AsyncExitStack.__aexit__``，再停线程。
anyio 的 cancel scope 要求 enter/exit 在同一任务内，跨任务关闭会报
"Attempted to exit cancel scope in a different task"；直接杀线程会在 Windows
上留下孤儿子进程（stdio 模式下就是那个 MCP server 进程）。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from datetime import timedelta
from enum import Enum
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import ServerCapabilities, Tool

from ..session.resilience import RetryableToolError, RetryableToolTimeout
from .config import MCPServerSpec
from .loop import AsyncLoopThread

log = logging.getLogger(__name__)


class ConnectionState(str, Enum):
    """连接状态（供清单展示与排查）。"""

    CONNECTING = "connecting"
    READY = "ready"
    DISCONNECTED = "disconnected"
    CLOSED = "closed"


class MCPServerUnavailable(RuntimeError):
    """连接、握手或调用失败（启动期跳过该 server，调用期转成工具错误）。"""


class MCPTransportError(RetryableToolError):
    """MCP 传输层失败：请求可能未送达，或连接在响应前中断。

    继承 :class:`~agent.session.resilience.RetryableToolError`：进入可重试白名单，
    并在重试耗尽后转成模型可见的工具错误。只有注册表判定为"可安全重发"的工具
    才会真正重试，见 :func:`fiagent.mcp.registry.non_retryable_tools`。
    """


class MCPCallTimeout(RetryableToolTimeout):
    """单次 MCP 调用超时。请求可能仍在 server 侧执行，重发是否安全由工具白名单决定。"""


class MCPServerConnection:
    """一个 MCP server 连接（可自愈）。

    Args:
        spec: server 配置。
        loop: 承载该连接的后台事件循环。
        connect_timeout: 握手（启动子进程 + initialize + tools/list）的等待上限。
        call_timeout: 单次工具调用超时；server 配置里声明了则以配置为准。
        reconnect_cooldown: 重连冷却（秒）。冷却窗口内的失败不再尝试重建。
        on_tools_changed: 工具清单变化时的回调（热刷新用，在刷新线程里被调用）。
    """

    def __init__(
        self,
        spec: MCPServerSpec,
        loop: AsyncLoopThread,
        *,
        connect_timeout: float = 30.0,
        call_timeout: float = 120.0,
        reconnect_cooldown: float = 2.0,
        retry_on_disconnect: bool = False,
        on_tools_changed: Callable[["MCPServerConnection"], None] | None = None,
    ) -> None:
        self.spec = spec
        self._loop = loop
        self._connect_timeout = connect_timeout
        self._call_timeout = spec.timeout_seconds or call_timeout
        self._reconnect_cooldown = max(reconnect_cooldown, 0.0)
        self._retry_on_disconnect = retry_on_disconnect
        self._on_tools_changed = on_tools_changed

        # 状态与连接字段都受同一把锁保护：调用发生在请求线程，
        # 安装/清理发生在事件循环线程，两侧都会读写。
        self._mutex = threading.RLock()
        self._state: ConnectionState = ConnectionState.CONNECTING
        self._session: ClientSession | None = None
        self._tools: list[Tool] = []
        self._capabilities: ServerCapabilities | None = None
        self._generation = 0
        self._last_error: str | None = None
        self._next_retry_at = 0.0

        self._task: concurrent.futures.Future[None] | None = None
        self._stop_event: asyncio.Event | None = None
        # 首次握手结果用 threading.Event 传递：asyncio.Future 不能跨循环 set_result。
        self._ready = threading.Event()
        self._handshake_error: BaseException | None = None

        # 重连串行化：多个请求线程同时发现断线时只允许一个去重建
        self._reconnect_lock = threading.Lock()

        # 同一 server 的工具调用串行化：多数 server 是单进程，
        # 并发请求只会让 server 侧内部排队，却在客户端引入竞态排查成本。
        self._call_lock = threading.Lock()

    # ------------------------------------------------------------------ 启动
    def begin(self) -> None:
        """把握手协程投递到事件循环，立即返回（供多 server 并行启动）。"""
        with self._mutex:
            if self._task is not None:
                return
            self._state = ConnectionState.CONNECTING
            self._ready.clear()
            self._handshake_error = None
            stop_event = asyncio.Event()
            self._stop_event = stop_event
            self._task = self._loop.spawn(self._serve(stop_event))

    def wait_ready(self) -> None:
        """等待首次握手结果。

        Raises:
            MCPServerUnavailable: 握手失败或超时。
        """
        self.begin()
        if not self._ready.wait(self._connect_timeout):
            self.stop()
            raise MCPServerUnavailable(
                f"MCP server {self.spec.name} 连接超时（{self._connect_timeout:.0f}s）"
            )
        if self._handshake_error is not None:
            self.stop()
            raise MCPServerUnavailable(
                f"MCP server {self.spec.name} 连接失败：{_describe_failure(self._handshake_error)}"
            )
        if not self.tools:
            log.warning("MCP server %s 未暴露任何工具", self.spec.name)

    def start(self) -> None:
        """建立连接并取回工具清单（同步阻塞）。"""
        self.begin()
        self.wait_ready()

    async def _serve(self, stop_event: asyncio.Event) -> None:
        """建立一次连接并保持到停止事件触发；异常退出即"连接已断"。

        传输与会话都从同一个 ``AsyncExitStack`` 进出：anyio 的 cancel scope
        不允许跨任务退出，所以整个生命周期必须在一个协程里。
        """
        with self._mutex:
            self._generation += 1
            generation = self._generation
        try:
            async with AsyncExitStack() as stack:
                read, write = await self._open_transport(stack)
                session = await stack.enter_async_context(
                    ClientSession(
                        read,
                        write,
                        read_timeout_seconds=timedelta(seconds=self._connect_timeout),
                        message_handler=self._on_message,
                    )
                )
                await session.initialize()
                listed = await session.list_tools()
                with self._mutex:
                    if self._generation != generation:
                        # 已被更新的连接替代：本次结果直接丢弃，不覆盖新状态
                        return
                    self._session = session
                    self._tools = list(listed.tools)
                    self._capabilities = session.get_server_capabilities()
                    self._state = ConnectionState.READY
                    self._last_error = None
                    self._next_retry_at = 0.0
                self._ready.set()
                await stop_event.wait()
        except BaseException as exc:  # noqa: BLE001 - 统一转成"该 server 不可用"
            # 首次握手失败由 wait_ready 抛给调用方；已有过连接的崩溃只记日志
            first_handshake = not self._ready.is_set()
            with self._mutex:
                if self._generation == generation:
                    self._handshake_error = exc
                    self._last_error = _describe_failure(exc)
                    self._state = ConnectionState.DISCONNECTED
            self._ready.set()
            if not first_handshake:
                log.warning("MCP server %s 连接中断：%s", self.spec.name, _describe_failure(exc))
        finally:
            with self._mutex:
                if self._generation == generation:
                    self._session = None
                    if self._state is not ConnectionState.CLOSED:
                        self._state = ConnectionState.DISCONNECTED

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        """按配置打开传输，返回 ``(read, write)`` 两条消息流。"""
        spec = self.spec
        if spec.transport == "stdio":
            params = StdioServerParameters(
                command=spec.command or "",
                args=list(spec.args),
                env=dict(spec.env) or None,
                cwd=spec.cwd,
            )
            # errlog 保持 sys.stderr：server 的启动错误只出现在这里，
            # 重定向到日志文件会丢掉"为什么起不来"的唯一线索。
            return await stack.enter_async_context(stdio_client(params, errlog=sys.stderr))

        read, write, _get_session_id = await stack.enter_async_context(
            streamablehttp_client(
                spec.url or "",
                headers=dict(spec.headers) or None,
                timeout=float(self._connect_timeout),
            )
        )
        return read, write

    async def _on_message(self, message: Any) -> None:
        """接收服务端通知：工具清单变化时投递刷新，不阻塞接收循环。

        为什么只投递不处理：本回调运行在 ``ClientSession`` 的接收任务里，
        若在这里 ``await session.list_tools()``，响应同样要由该任务处理，会自锁。
        """
        root = getattr(message, "root", message)
        method = getattr(root, "method", None)
        if method not in ("notifications/tools/list_changed", "notifications/resources/list_changed"):
            return
        callback = self._on_tools_changed
        if callback is None:
            return
        try:
            callback(self)
        except Exception as exc:  # noqa: BLE001 - 回调失败不能影响接收循环
            log.warning("MCP server %s 工具清单刷新触发失败：%s", self.spec.name, exc)

    # ------------------------------------------------------------------ 重连
    def _ensure_ready(self) -> ClientSession:
        """返回可用会话；不可用时尝试重建（重连失败后才进入冷却窗口）。

        冷却只在**重连失败**后生效，不在每次调用时刷新——否则同一次 ``call_tool``
        内部的重试会立刻被自己的冷却挡住，重试形同虚设。
        """
        with self._mutex:
            if self._state is ConnectionState.CLOSED:
                raise MCPServerUnavailable(f"MCP server {self.spec.name} 已关闭")
            if self._session is not None and self._state is ConnectionState.READY:
                return self._session
            now = time.monotonic()
            if now < self._next_retry_at:
                raise MCPServerUnavailable(
                    f"MCP server {self.spec.name} 不可用（{self._last_error or '连接已断开'}），"
                    f"重连冷却中（{self._next_retry_at - now:.1f}s）"
                )

        self._reconnect()
        with self._mutex:
            if self._session is None:
                raise MCPServerUnavailable(
                    f"MCP server {self.spec.name} 重连失败（{self._last_error or '未知原因'}）"
                )
            return self._session

    def _reconnect(self) -> None:
        """拆掉旧协程并重新握手（同步阻塞，调用线程执行；并发时只重建一次）。"""
        with self._reconnect_lock:
            with self._mutex:
                if self._state is ConnectionState.CLOSED:
                    return
                if self._session is not None and self._state is ConnectionState.READY:
                    # 别的线程已经修好了，本次直接复用
                    return
            log.info("MCP server %s 尝试重连（当前代数 %d）", self.spec.name, self._generation)
            self._teardown(self._connect_timeout)
            # 自己重置就绪标志，不依赖 begin()：否则上一轮的 set 状态会让
            # wait_ready 立即返回，把"没连上"误判成"重连成功"。
            self._ready.clear()
            self._handshake_error = None
            self.begin()
            if not self._ready.wait(self._connect_timeout):
                with self._mutex:
                    self._last_error = f"重连超时（{self._connect_timeout:.0f}s）"
                    self._state = ConnectionState.DISCONNECTED
                    self._next_retry_at = time.monotonic() + self._reconnect_cooldown
                # 只回收本次尝试的资源，**不能** stop()：那会把状态置为 CLOSED，
                # 之后连冷却过后的重试机会都没有了（表现为"永久不可用"）。
                self._teardown(1)
                return
            if self._handshake_error is not None:
                with self._mutex:
                    self._last_error = _describe_failure(self._handshake_error)
                    self._state = ConnectionState.DISCONNECTED
                    self._next_retry_at = time.monotonic() + self._reconnect_cooldown
                self._teardown(1)
                return
            with self._mutex:
                self._next_retry_at = 0.0
            log.info("MCP server %s 重连成功（%d 个工具）", self.spec.name, len(self._tools))
            callback = self._on_tools_changed
            if callback is not None:
                # 重连后工具清单可能变了：让上层同步注册表
                try:
                    callback(self)
                except Exception as exc:  # noqa: BLE001
                    log.warning("MCP server %s 重连后刷新清单失败：%s", self.spec.name, exc)

    def _teardown(self, timeout: float) -> None:
        """停止并回收当前协程（幂等）。"""
        with self._mutex:
            stop_event = self._stop_event
            task = self._task
            self._stop_event = None
            self._task = None
            self._session = None
            if self._state is not ConnectionState.CLOSED:
                self._state = ConnectionState.DISCONNECTED
        if stop_event is not None:
            try:
                self._loop.submit(_set_event(stop_event), timeout=min(timeout, 5))
            except Exception:  # noqa: BLE001 - 事件循环可能已关闭
                pass
        if task is not None:
            try:
                task.result(min(timeout, 5))
            except Exception:  # noqa: BLE001 - 已取消/已抛错都算正常
                pass
            if not task.done():
                task.cancel()

    # ------------------------------------------------------------------ 调用
    @property
    def tools(self) -> Sequence[Tool]:
        """当前工具清单（只读快照）。"""
        with self._mutex:
            return tuple(self._tools)

    @property
    def capabilities(self) -> ServerCapabilities | None:
        """服务端声明的能力（用于判断是否提供 resources）。"""
        with self._mutex:
            return self._capabilities

    @property
    def state(self) -> ConnectionState:
        with self._mutex:
            return self._state

    @property
    def last_error(self) -> str | None:
        with self._mutex:
            return self._last_error

    @property
    def generation(self) -> int:
        """连接代数：每次重建 +1，便于日志区分"是不是同一条连接"。"""
        with self._mutex:
            return self._generation

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """同步调用一个工具，返回 :class:`mcp.types.CallToolResult`。

        **本方法不判断幂等性**：连接中断时无法判断"请求没送到"还是"已执行完但
        响应丢了"。可重发的判定由注册表按 server / 工具配置完成（见
        :func:`fiagent.mcp.registry.non_retryable_tools`），重试由
        :func:`fiagent.orchestration.tool_wrappers.make_tool_retry_wrapper` 执行。
        本方法只把失败分类成"传输层可重试"与"连接不可用"，不自行重发；
        ``MCP_RETRY_ON_DISCONNECT`` 是连接层的额外自愈开关，默认关闭。

        Raises:
            MCPCallTimeout: 调用超时；属于传输层失败。
            MCPTransportError: 其他传输层失败；属于传输层失败。
            MCPServerUnavailable: 会话不可用或重连失败；不可重试。
        """
        attempts = 2 if self._retry_on_disconnect else 1
        with self._call_lock:
            last_exc: BaseException | None = None
            for attempt in range(1, attempts + 1):
                session = self._ensure_ready()
                try:
                    return self._loop.submit(
                        session.call_tool(
                            name,
                            arguments,
                            read_timeout_seconds=timedelta(seconds=self._call_timeout),
                        ),
                        # 本地多等 5 秒：让 server 侧的超时先触发，错误信息更具体
                        timeout=self._call_timeout + 5,
                    )
                except TimeoutError as exc:
                    # 超时说明 server 还活着，只是慢；重连没有意义，但传输层可重试。
                    raise MCPCallTimeout(
                        f"MCP 工具 {self.spec.name}/{name} 调用超时（{self._call_timeout:.0f}s）"
                    ) from exc
                except Exception as exc:  # noqa: BLE001 - 传输层异常一律按"可能断连"处理
                    last_exc = exc
                    with self._mutex:
                        self._last_error = _describe_failure(exc)
                        self._state = ConnectionState.DISCONNECTED
                    if attempt < attempts:
                        log.warning(
                            "MCP server %s 调用 %s 失败，按配置重试：%s",
                            self.spec.name,
                            name,
                            _describe_failure(exc),
                        )
            raise MCPTransportError(
                f"MCP 工具 {self.spec.name}/{name} 调用失败：{_describe_failure(last_exc)}"
            ) from last_exc

    def read_resource(self, uri: str) -> Any:
        """读取一个资源，返回 :class:`mcp.types.ReadResourceResult`。"""
        with self._call_lock:
            session = self._ensure_ready()
            try:
                return self._loop.submit(
                    session.read_resource(uri),
                    timeout=self._call_timeout + 5,
                )
            except TimeoutError as exc:
                raise MCPCallTimeout(
                    f"MCP 资源 {uri} 读取超时（{self._call_timeout:.0f}s）"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise MCPTransportError(
                    f"MCP 资源 {uri} 读取失败：{_describe_failure(exc)}"
                ) from exc

    def refresh_tools(self) -> list[Tool]:
        """重新拉取工具清单（热刷新与重连后同步用）。"""
        with self._call_lock:
            session = self._ensure_ready()
            listed = self._loop.submit(
                session.list_tools(), timeout=self._connect_timeout
            )
            tools = list(listed.tools)
            with self._mutex:
                self._tools = tools
            return tools

    def list_resources(self) -> list[Any]:
        """拉取资源清单（server 未声明 resources 能力时返回空表）。"""
        capabilities = self.capabilities
        if capabilities is None or capabilities.resources is None:
            return []
        with self._call_lock:
            session = self._ensure_ready()
            try:
                listed = self._loop.submit(
                    session.list_resources(), timeout=self._connect_timeout
                )
            except Exception as exc:  # noqa: BLE001 - 资源清单拉取失败不影响工具
                log.warning("MCP server %s 资源清单拉取失败：%s", self.spec.name, _describe_failure(exc))
                return []
            return list(listed.resources)

    def ping(self) -> None:
        """发送一次 ping（健康检查用）。

        Raises:
            MCPServerUnavailable: ping 失败；同时把连接标记为不可用，
                让下一次工具调用触发重连（而不是等 ping 自己修好）。
        """
        with self._call_lock:
            try:
                session = self._ensure_ready()
                self._loop.submit(session.send_ping(), timeout=min(self._connect_timeout, 10))
            except MCPServerUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                with self._mutex:
                    self._state = ConnectionState.DISCONNECTED
                    self._last_error = _describe_failure(exc)
                raise MCPServerUnavailable(
                    f"MCP server {self.spec.name} 健康检查失败：{_describe_failure(exc)}"
                ) from exc

    # ------------------------------------------------------------------ 关闭
    def stop(self) -> None:
        """关闭连接；重复调用无副作用。"""
        with self._mutex:
            if self._state is ConnectionState.CLOSED:
                return
            self._state = ConnectionState.CLOSED
        self._teardown(10)


async def _set_event(event: asyncio.Event) -> None:
    """在事件循环里置位（``Event`` 只能在所属循环里操作）。"""
    event.set()


def _describe_failure(exc: BaseException | None) -> str:
    """把 anyio 的 ExceptionGroup 展开成可读的一行说明。"""
    if exc is None:
        return "未知原因"
    if isinstance(exc, BaseExceptionGroup):
        parts = [_describe_failure(item) for item in exc.exceptions]
        return "; ".join(parts)
    text = str(exc).strip()
    return text or type(exc).__name__


__all__ = [
    "ConnectionState",
    "MCPServerConnection",
    "MCPServerUnavailable",
]
