"""历史读写适配：把压缩服务与 LangGraph 的 checkpoint 细节隔开。

压缩服务只依赖 :class:`HistoryStore` 这两个能力（读历史 / 追加消息），因此可以用
列表实现做单测，不需要启动图与检查点。

**写入前必须确认图没有挂起在 ``interrupt()`` 上**：实测在挂起态调用
``update_state`` 会清空 interrupt 载荷，之后 ``Command(resume=...)`` 不再执行被批准
的工具，批准动作被静默丢弃（与 ``server.runner.append_notes`` 是同一个故障模式）。
因此 :meth:`LangGraphHistoryStore.append` 在挂起态直接拒绝，由服务层记录跳过。
"""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.messages import BaseMessage

from ..orchestration.runtime import collect_interrupts


class PendingInterruptError(RuntimeError):
    """图正挂在中断上，此时写入 checkpoint 会破坏挂起状态。"""


class HistoryStore(Protocol):
    """压缩服务所需的历史读写能力。"""

    def history(self) -> list[BaseMessage]:
        """读取当前会话的完整历史（含已被压缩的旧消息）。"""
        ...

    def has_pending_interrupt(self) -> bool:
        """当前是否挂起在审批或提问中断上。"""
        ...

    def append(self, message: BaseMessage) -> None:
        """把一条消息追加到会话历史末尾。"""
        ...


class LangGraphHistoryStore:
    """基于 LangGraph 状态快照的读写实现。

    Args:
        agent: 编译后的图（``CompiledStateGraph``）。
        config: 本轮运行的 ``RunnableConfig``（含 ``configurable.thread_id``）。

    ``get_state`` 每次调用都读一次快照，不做实例级缓存：一轮最多读两次
    （判定 + 写入前确认），缓存省下的开销不值得引入"快照过期"这类隐蔽问题。
    """

    def __init__(self, agent: Any, config: dict[str, Any]) -> None:
        self._agent = agent
        self._config = config

    def _state(self) -> Any:
        """读取图状态快照。"""
        return self._agent.get_state(self._config)

    def history(self) -> list[BaseMessage]:
        """从 ``values["messages"]`` 取出完整历史（缺失时返回空表）。"""
        state = self._state()
        values = getattr(state, "values", None) or {}
        messages = values.get("messages") or []
        return list(messages)

    def has_pending_interrupt(self) -> bool:
        """复用 :func:`fiagent.orchestration.runtime.collect_interrupts` 的判定。"""
        return bool(collect_interrupts(self._state()))

    def append(self, message: BaseMessage) -> None:
        """追加一条消息。

        Raises:
            PendingInterruptError: 图正挂在中断上（调用方应跳过本次写入）。
        """
        if self.has_pending_interrupt():
            raise PendingInterruptError("会话挂起在中断上，跳过 checkpoint 写入")
        self._agent.update_state(self._config, {"messages": [message]})
