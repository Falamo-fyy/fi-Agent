"""把 asyncio 协程桥接成同步调用：一个后台事件循环线程。

**为什么需要这一层**：MCP 官方 SDK（``mcp``）的传输与 :class:`~mcp.ClientSession`
全是 async 上下文管理器，而本仓库的 Agent 执行链是**同步**的——
``server/runner.py`` 用 ``fiagent.stream(...)``，``fiagent/graph.py`` 用 ``tool.invoke``，
LangChain 的同步执行路径不会 await 协程工具（async-only 工具在同步链上直接抛
``NotImplementedError``）。把整条链改成 async 的代价是重写 runner、CLI 与全部中间件，
与本需求（给助手加外部工具）不成比例。

**代价与约束**：每个 MCP 连接都绑定在这个线程的循环上，所有工具调用必须经
:meth:`AsyncLoopThread.submit` 把协程投递过去再同步等结果。因此：

* 工具调用的并发度受该循环调度，不受 HTTP 线程池影响——这是刻意的，
  MCP server 多为单进程，串行调用本来就不会更快；
* 任何阻塞调用都不能写在投递的协程里，否则会卡住同循环的其它 server。

不采用的做法：每次工具调用新建 ``asyncio.run``。stdio server 会因此被反复
拉起/杀掉，有状态的 server（浏览器、数据库连接池）会丢失上下文，
且每次握手带来数百毫秒额外延迟。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

log = logging.getLogger(__name__)

_T = TypeVar("_T")


class AsyncLoopClosed(RuntimeError):
    """后台循环已关闭，无法再投递任务。"""


class AsyncLoopThread:
    """常驻后台事件循环：提交协程、同步取结果。

    Args:
        name: 线程名，便于在日志与线程转储里辨认。
        start_timeout: 循环启动的等待上限（秒）。
    """

    def __init__(self, name: str = "mcp-loop", start_timeout: float = 5.0) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        if not self._ready.wait(start_timeout):
            # 起不来属于环境异常（线程被限制等），直接失败，不降级成"工具静默不可用"
            raise AsyncLoopClosed(f"后台事件循环在 {start_timeout}s 内未启动")

    def _run(self) -> None:
        """线程主体：安装循环并运行到 ``stop``。"""
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            # run_forever 退出后仍有未完成的取消回调需要跑完，否则会泄漏 task 警告
            self._loop.run_until_complete(self._cancel_pending())

    async def _cancel_pending(self) -> None:
        """取消循环里剩余的所有任务。"""
        tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------ 投递
    def spawn(self, coro: Coroutine[Any, Any, _T]) -> concurrent.futures.Future[_T]:
        """投递协程并立即返回 future（长驻任务用，例如保持连接的会话协程）。"""
        if self._closed:
            coro.close()
            raise AsyncLoopClosed("后台事件循环已关闭")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def submit(self, coro: Coroutine[Any, Any, _T], timeout: float | None = None) -> _T:
        """投递协程并同步等待结果。

        Args:
            coro: 待执行协程。
            timeout: 等待上限（秒）；超时会取消该协程并抛 :class:`TimeoutError`。

        Raises:
            AsyncLoopClosed: 循环已关闭。
            TimeoutError: 超过 ``timeout`` 仍未完成。
            Exception: 协程内部异常原样抛出。
        """
        future = self.spawn(coro)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError as exc:
            # 取消只是为了不再占用 server 侧资源；结果已经没人等了
            future.cancel()
            raise TimeoutError(f"操作超时（{timeout}s）") from exc

    # ------------------------------------------------------------------ 关闭
    def close(self, timeout: float = 10.0) -> None:
        """关闭循环并等待线程退出；重复调用无副作用。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except RuntimeError:  # pragma: no cover - 循环已自行停止
            pass
        self._thread.join(timeout)
        if self._thread.is_alive():  # pragma: no cover - 只在无法中断时出现
            log.warning("MCP 事件循环线程在 %.1fs 内未退出", timeout)

    @property
    def closed(self) -> bool:
        return self._closed


__all__ = ["AsyncLoopClosed", "AsyncLoopThread"]
