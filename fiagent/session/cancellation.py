"""单轮运行的中断信号：把"用户点了停止"从浏览器一路传到工具子进程。

为什么需要它：HTTP 断开只会让服务端停止**发送**事件，同步 Agent 仍在工作线程里
继续跑（模型还在流、shell 还在执行）。没有显式信号时，用户看到的是"停了"，
实际后果却是：工具继续产生副作用、checkpoint 里留下只有 ``tool_call`` 没有结果的
历史、下一轮被模型 API 以 400 拒绝。

三层协作：

1. :class:`TurnCancellation` 是本轮的唯一信号源，可被 HTTP 线程（停止接口 /
   客户端断开）安全地跨线程触发；
2. 工具把"可中断的东西"注册进来（目前是 shell 子进程的强杀回调）。:meth:`cancel`
   会**立即**执行这些回调，所以阻塞在工具里的运行能马上返回；
3. 模型节点在每次拿块前检查信号，已取消就抛 :class:`TurnCancelled`；``recover``
   对它的处理是"直接结束、不写补偿消息"，避免把用户主动停止误记成失败。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)

#: 取消回调的唯一标识（用于注册/注销配对）。
KillerToken = int


class TurnCancelled(Exception):
    """本轮被用户主动中断。

    刻意继承 ``Exception`` 而不是 ``BaseException``：它需要经过 LangGraph 的
    ``error_handler`` 收尾；同时它不在任何 ``retry_on`` 白名单里，不会被重试。
    """


class TurnCancellation:
    """一轮对话的中断信号 + 可中断资源登记表。

    线程安全：``cancel()`` 通常由 HTTP 请求线程调用，``register`` / ``revoke``
    由 Agent 工作线程调用，二者可能并发。
    """

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._killers: dict[KillerToken, Callable[[], None]] = {}
        self._next_token = 0

    @property
    def cancelled(self) -> bool:
        """是否已请求中断（只读，可在任意线程调用）。"""
        return self._cancelled.is_set()

    def cancel(self) -> None:
        """请求中断，并立即执行所有已登记的资源回收回调。

        回调只做"让阻塞调用尽快返回"（例如强杀子进程），不做业务收尾：
        收尾由 Agent 节点在正常返回路径上完成，避免在 HTTP 线程里碰图状态。
        """
        with self._lock:
            if self._cancelled.is_set():
                return
            self._cancelled.set()
            killers = list(self._killers.values())
            self._killers.clear()
        for killer in killers:
            try:
                killer()
            except Exception:  # noqa: BLE001 - 单个回调失败不能挡住其它资源回收
                log.warning("中断回调执行失败", exc_info=True)

    def raise_if_cancelled(self) -> None:
        """已中断则抛 :class:`TurnCancelled`，供节点/模型循环做协作式退出。"""
        if self._cancelled.is_set():
            raise TurnCancelled("本轮已被用户中断")

    def register(self, killer: Callable[[], None]) -> KillerToken:
        """登记一个"中断时立即执行"的回调，返回注销用令牌。

        若中断已经发生，回调会被**立即**执行——否则"取消发生在注册之前"的竞态
        会让子进程无人回收。
        """
        with self._lock:
            if not self._cancelled.is_set():
                token = self._next_token
                self._next_token += 1
                self._killers[token] = killer
                return token
        killer()
        return -1

    def revoke(self, token: KillerToken) -> None:
        """注销回拨（资源已正常结束，不需要再被强杀）。"""
        with self._lock:
            self._killers.pop(token, None)
