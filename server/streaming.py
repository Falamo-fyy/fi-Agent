"""把同步 Agent 事件流桥接成 SSE：客户端断开后，Agent 仍能正确收尾。

为什么需要独立泵线程：starlette 对同步迭代器走线程池，客户端断开只会取消
「等待下一个事件」，线程池里的 ``next()`` 仍继续执行，Agent 因此感知不到用户
已经离开。泵线程把「生产事件」与「HTTP 连接」解耦：

* HTTP 侧只消费队列，断开时触发 ``on_disconnect``（取消本轮信号）；
* 泵线程继续把当前超步跑完并把事件丢弃，checkpoint 不会停在半截；
* 无论正常结束、异常还是断开，``on_finish`` 只执行一次，用来归还并发额度、
  注销运行登记。
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

import anyio
from starlette.responses import StreamingResponse

#: 队列结束标记（与正常事件字典区分）。
_END = object()


class AgentStream:
    """在独立线程里消费同步事件迭代器，并把它变成 SSE 响应。"""

    def __init__(
        self,
        events: Iterator[dict[str, Any]],
        *,
        on_finish: Callable[[], None],
    ) -> None:
        self._events = events
        self._on_finish = on_finish
        self._queue: queue.Queue[Any] = queue.Queue()
        self._finished = threading.Event()
        self._thread = threading.Thread(target=self._pump, name="agent-stream", daemon=True)

    def start(self) -> AgentStream:
        """启动泵线程（幂等）。"""
        if not self._thread.is_alive() and not self._finished.is_set():
            self._thread.start()
        return self

    @property
    def finished(self) -> bool:
        """泵线程是否已经结束（事件已全部入队或已失败）。"""
        return self._finished.is_set()

    def join(self, timeout: float | None = None) -> bool:
        """等待泵线程结束（测试与停止接口使用）；返回是否已结束。"""
        return self._finished.wait(timeout)

    def _pump(self) -> None:
        """把同步事件流搬进队列；异常也转成 ``error`` 事件，不让流悬空。"""
        try:
            for event in self._events:
                self._queue.put(event)
        except Exception as exc:  # noqa: BLE001 - 事件流内部异常要下发给前端
            self._queue.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            try:
                self._on_finish()
            finally:
                self._finished.set()
                self._queue.put(_END)

    async def sse(self, *, on_disconnect: Callable[[], None]) -> Any:
        """异步生成 SSE 文本；断开时调用 ``on_disconnect`` 取消本轮。"""
        try:
            while True:
                # 队列读取放到线程池：不阻塞事件循环，且取消响应时能立刻退出循环。
                item = await anyio.to_thread.run_sync(self._queue.get, abandon_on_cancel=True)
                if item is _END:
                    return
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            if not self.finished:
                on_disconnect()

    def response(self, *, on_disconnect: Callable[[], None], headers: dict[str, str]) -> StreamingResponse:
        """包装成 starlette 流式响应。"""
        return StreamingResponse(
            self.sse(on_disconnect=on_disconnect),
            media_type="text/event-stream",
            headers=headers,
        )
