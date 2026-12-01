"""进行中的轮次登记：按会话串行、可被停止接口找到并中断。

三个职责：

* **互斥**：同一 ``thread_id`` 同时只允许一轮。并发提交会让两个 super-step
  交错写同一份 checkpoint，是上一轮"悬空 tool_call"事故的源头之一；
* **可寻址**：停止接口只拿到 ``thread_id``，必须能反查到这一轮的中断信号；
* **可等待**：停止接口返回前等这一轮真正退出，前端随后立即发送新消息时不会再
  撞上 409。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from fiagent.session.cancellation import TurnCancellation


class ConcurrentTurn(Exception):
    """同一会话已有一轮在运行（调用方应先把上一轮停掉）。"""

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"会话 {thread_id} 已有一轮在运行")
        self.thread_id = thread_id


@dataclass
class ActiveRun:
    """一轮运行的句柄：中断信号 + 结束通知。"""

    thread_id: str
    cancellation: TurnCancellation = field(default_factory=TurnCancellation)
    done: threading.Event = field(default_factory=threading.Event)


class RunRegistry:
    """``thread_id → ActiveRun`` 的线程安全登记表。"""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._runs: dict[str, ActiveRun] = {}

    def begin(self, thread_id: str) -> ActiveRun:
        """登记一轮；同一会话已有运行则抛 :class:`ConcurrentTurn`。"""
        with self._guard:
            if thread_id in self._runs:
                raise ConcurrentTurn(thread_id)
            run = ActiveRun(thread_id=thread_id)
            self._runs[thread_id] = run
            return run

    def current(self, thread_id: str) -> ActiveRun | None:
        """当前正在运行的一轮（没有则 ``None``）。"""
        with self._guard:
            return self._runs.get(thread_id)

    def cancel(self, thread_id: str) -> bool:
        """请求中断；返回是否确实存在一轮在运行。"""
        run = self.current(thread_id)
        if run is None:
            return False
        run.cancellation.cancel()
        return True

    def finish(self, run: ActiveRun) -> None:
        """注销一轮并唤醒等待者（幂等，重复调用无副作用）。"""
        with self._guard:
            if self._runs.get(run.thread_id) is run:
                del self._runs[run.thread_id]
        run.done.set()

    def active_thread_ids(self) -> set[str]:
        """当前有轮次在运行的会话标识（会话数量裁剪时用来跳过这些会话）。"""
        with self._guard:
            return set(self._runs)

    def wait(self, thread_id: str, timeout: float) -> bool:
        """等待该会话当前一轮结束；返回是否在超时前结束。"""
        run = self.current(thread_id)
        return True if run is None else run.done.wait(timeout)
