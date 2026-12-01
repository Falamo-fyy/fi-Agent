"""provider"过长"错误的识别：纯函数，只读异常类型与文案。

为什么需要单独识别：压缩请求本身也可能超长，这时的正确处置是"缩比 + 降级重试"，
而不是把它当成普通失败。识别必须保守——把限流、鉴权错误误判成"过长"会导致
无意义的重复请求与计费。

判定口径：
* 文案命中 :data:`OVERFLOW_MARKERS` 之一；
* 若异常带 HTTP 状态码，必须是 400 / 413 / 422（其它状态码一律不算）；
* 沿 ``__cause__`` / ``__context__`` 链最多看 3 层（SDK 常把底层错误包一层）。
"""

from __future__ import annotations

#: 各家"输入过长"的稳定文案片段（小写比较）。
#: 来源：OpenAI ``context_length_exceeded``、Anthropic ``prompt is too long``、
#: Azure / 兼容网关的 ``maximum context length`` / ``reduce the length`` 等。
OVERFLOW_MARKERS: tuple[str, ...] = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "input is too long",
    "request too large",
    "reduce the length of the messages",
    "too many tokens",
    "exceeds the maximum",
)

#: 可能出现"过长"语义的 HTTP 状态码。
OVERFLOW_STATUS: frozenset[int] = frozenset({400, 413, 422})

#: 异常链的最大追溯深度。
_MAX_DEPTH = 3


def _status_of(exc: BaseException) -> int | None:
    """取异常上的 HTTP 状态码（不同 SDK 字段名不同）。"""
    for attribute in ("status_code", "status", "http_status", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def is_context_overflow(exc: BaseException) -> bool:
    """异常是否为 provider 的"输入超过窗口"拒绝。"""
    current: BaseException | None = exc
    for _ in range(_MAX_DEPTH):
        if current is None:
            return False
        text = f"{type(current).__name__}: {current}".lower()
        if any(marker in text for marker in OVERFLOW_MARKERS):
            status = _status_of(current)
            if status is None or status in OVERFLOW_STATUS:
                return True
        current = current.__cause__ or current.__context__
    return False
