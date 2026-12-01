"""模型请求视图：把"完整历史"收敛成"应发给模型的消息"。

压缩不删除 checkpoint 里的旧消息（审计与历史回看需要它们），只追加一条带标记的
checkpoint 消息。因此**每一轮请求都要过滤**：从最后一条 checkpoint 消息起算，
之前的消息一律不发。这个过滤是纯函数，由编排层统一调用：

* :func:`fiagent.orchestration.graph.prepare` 计算工具可见性前调用；
* :func:`fiagent.orchestration.graph.call_model` 组装请求前调用。

**过滤与 ``COMPACTION_AUTO`` 开关解耦**：关掉自动压缩后，已经压缩过的会话仍然
要按 checkpoint 过滤，否则旧历史会被重新灌回模型（不报错，但成本翻倍、且模型会
看到两份互相矛盾的状态）。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from .constants import CHECKPOINT_MARKER_KEY


def is_checkpoint_message(message: BaseMessage) -> bool:
    """该消息是否为压缩注入的 checkpoint。"""
    kwargs = getattr(message, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return False
    return isinstance(kwargs.get(CHECKPOINT_MARKER_KEY), dict)


def last_checkpoint_index(messages: list[BaseMessage]) -> int | None:
    """最后一条 checkpoint 消息的下标；没有则 ``None``。"""
    for index in range(len(messages) - 1, -1, -1):
        if is_checkpoint_message(messages[index]):
            return index
    return None


def compacted_view(messages: list[BaseMessage]) -> list[BaseMessage]:
    """返回应发给模型的消息视图。

    没有 checkpoint 时原样返回同一列表对象（零拷贝，热路径不产生垃圾）；有 checkpoint
    时返回 ``[checkpoint, 其后所有消息]``。checkpoint 本身是 user 消息，其后一定是
    新一轮的 user 消息，因此不会出现"以 tool_result 开头"的非法序列。
    """
    index = last_checkpoint_index(messages)
    if index is None:
        return messages
    return messages[index:]


def checkpoint_metadata(message: BaseMessage) -> dict[str, object]:
    """取 checkpoint 上的元数据（非 checkpoint 返回空字典）。"""
    kwargs = getattr(message, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return {}
    value = kwargs.get(CHECKPOINT_MARKER_KEY)
    return value if isinstance(value, dict) else {}
