"""同步事件流 → SSE 响应的协议适配。

事件在独立线程里生产：客户端断开只影响消费端，Agent 仍会按取消信号把
当前超步收尾（见 :mod:`server.streaming`）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from fastapi.responses import StreamingResponse

from server.streaming import AgentStream

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def sse_response(
    events: Iterator[dict[str, Any]],
    *,
    on_finish: Callable[[], None],
    on_disconnect: Callable[[], None],
) -> StreamingResponse:
    """把同步事件流包装成 SSE 响应。"""
    stream = AgentStream(events, on_finish=on_finish).start()
    return stream.response(on_disconnect=on_disconnect, headers=SSE_HEADERS)
