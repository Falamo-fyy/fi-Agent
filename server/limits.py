"""按用户的资源上限：并发轮次、工作区配额、单轮时长、单轮 token。

四项都属于"资源耗尽是业务事件，不是程序错误"，因此都映射成**明确的业务码**，
不允许落到 500：

===================  ==========  ==================================================
超限项               业务码       返回方式
===================  ==========  ==================================================
并发轮次            429         请求开始前拒绝（此时尚未发送响应头）
工作区配额           413         请求开始前拒绝
单轮 token           429         流已开始，只能以 ``error`` 事件带 ``code`` 结束
单轮时长             504         同上
===================  ==========  ==================================================

**为什么 token 是估算**：流式响应里厂商通常只在最后一块给出 ``usage_metadata``，
而限额必须在过程中生效。这里按"已输出字符数 / ``agent_token_chars_per_token``"
累计，属于保守估算（中英混排下实际 token 数一般不低于该值），误差方向安全。
需要精确值时应改为在 :mod:`server.runner` 逐块读取 ``usage_metadata`` 并回填，
那要求所有厂商适配层都提供该字段——当前不满足。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


class LimitExceeded(Exception):
    """某类资源上限被触发。

    Attributes:
        code: 机读业务码，随 ``error`` 事件或 HTTP 响应返回。
        http_status: 未开始发送响应时可用的 HTTP 状态码。
    """

    code = "limit_exceeded"
    http_status = 429

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConcurrentSessionLimit(LimitExceeded):
    """单用户同时进行的轮次过多。"""

    code = "too_many_active_sessions"
    http_status = 429


class WorkspaceQuotaExceeded(LimitExceeded):
    """单用户工作区磁盘占用超限。"""

    code = "workspace_quota_exceeded"
    http_status = 413


class TurnTimeout(LimitExceeded):
    """单轮耗时超限。"""

    code = "turn_timeout"
    http_status = 504


class TokenBudgetExceeded(LimitExceeded):
    """单轮 token 超限。"""

    code = "token_budget_exceeded"
    http_status = 429


class ConcurrencyGuard:
    """进程内按 principal 统计"正在跑"的轮次。

    只统计本进程：flashAgent 以单进程部署（多 worker 时上限按 worker 数放大，
    这一点在部署文档里写明，需要全局配额时应改用共享计数）。

    线程安全用最粗的锁——临界区只有一次字典读写，不值得引入更细的同步原语。
    """

    def __init__(self, limit: int) -> None:
        self._limit = max(int(limit), 1)
        self._active: dict[str, int] = {}
        self._lock = threading.Lock()

    def try_acquire(self, principal: str) -> None:
        """占用一个并发额度；超限抛 :class:`ConcurrentSessionLimit`。

        用于流式响应用：额度必须在**发送响应头之前**占用（超限才能返回 429），
        并由流结束时显式 :meth:`release`。忘记释放会导致该用户永久 429，
        因此调用方一律放在 ``try/finally`` 或生成器的 ``finally`` 里。
        """
        with self._lock:
            current = self._active.get(principal, 0)
            if current >= self._limit:
                raise ConcurrentSessionLimit(
                    f"并发会话数已达上限（{self._limit}），请等待当前回答结束后重试"
                )
            self._active[principal] = current + 1

    def release(self, principal: str) -> None:
        """归还一个并发额度（未占用时静默忽略）。"""
        with self._lock:
            remain = self._active.get(principal, 0) - 1
            if remain > 0:
                self._active[principal] = remain
            else:
                self._active.pop(principal, None)

    @contextmanager
    def slot(self, principal: str) -> Iterator[None]:
        """占用一个并发额度并在退出时归还。"""
        self.try_acquire(principal)
        try:
            yield
        finally:
            self.release(principal)

    def active(self, principal: str) -> int:
        """当前活跃轮次（测试与监控用）。"""
        with self._lock:
            return self._active.get(principal, 0)


class TurnBudget:
    """单轮对话的时长与 token 预算。"""

    def __init__(
        self,
        *,
        timeout_seconds: float,
        max_tokens: int,
        chars_per_token: float = 4.0,
        clock=time.monotonic,
    ) -> None:
        self._timeout = float(timeout_seconds)
        self._max_tokens = int(max_tokens)
        self._chars_per_token = max(float(chars_per_token), 0.1)
        self._clock = clock
        self._started = clock()
        self._chars = 0

    @property
    def elapsed(self) -> float:
        return self._clock() - self._started

    @property
    def estimated_tokens(self) -> int:
        return int(self._chars / self._chars_per_token)

    def consume(self, text: str) -> None:
        """记入一段输出文本；越限立即抛异常。"""
        self._chars += len(text)
        if self.estimated_tokens > self._max_tokens:
            raise TokenBudgetExceeded(
                f"本轮输出超过 token 上限（估算 {self.estimated_tokens} > {self._max_tokens}）"
            )

    def check_deadline(self) -> None:
        """检查是否超时；超时抛 :class:`TurnTimeout`。"""
        if self.elapsed > self._timeout:
            raise TurnTimeout(
                f"本轮耗时超过上限（{self.elapsed:.1f}s > {self._timeout:.1f}s）；"
                "可在 .env 中调大 AGENT_TURN_TIMEOUT_SECONDS"
            )


def enforce_turn_budget(
    events: Iterator[dict[str, Any]],
    budget: TurnBudget,
    *,
    on_limit: Callable[[], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """给事件流套上时长与 token 预算。

    超限时**不抛异常**（响应头已发出，抛异常只会断开连接、前端拿不到原因），
    而是产出一条带 ``code`` 的 ``error`` 事件后结束流。前端据此显示可读提示。

    Args:
        events: 底层事件流。
        budget: 单轮时长与 token 预算。
        on_limit: 超限时的额外动作（Web 链路传本轮中断信号，用来停模型流并强杀
            工具子进程）。不传则只结束事件流——同步 Agent 仍在工作线程里继续跑。

    Returns:
        包装后的事件流。
    """
    try:
        for event in events:
            budget.check_deadline()
            kind = event.get("type")
            if kind in {"token", "reasoning"}:
                budget.consume(str(event.get("content", "")))
            yield event
    except LimitExceeded as exc:
        if on_limit is not None:
            on_limit()
        yield {"type": "error", "code": exc.code, "message": exc.message}
    finally:
        # 预算耗尽后必须关闭内层迭代器：否则 Agent 仍在工作线程里继续跑
        # （``runner.iter_agent_events`` 的 ``finally`` 正是关闭图事件流的位置）。
        close = getattr(events, "close", None)
        if close is not None:
            close()
