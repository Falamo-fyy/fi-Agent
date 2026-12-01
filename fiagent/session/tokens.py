"""token 计量的公共层：把「消息有多少 token」收敛到一处实现。

两个口径并存是刻意设计，不是二选一：

* **实测**：厂商在 ``AIMessage.usage_metadata.input_tokens`` 里回报的 prompt
  用量。它包含 system、工具定义与完整历史，是唯一可用于阈值判断的精确值；
* **估算**：把文本字符数按 ``AGENT_TOKEN_CHARS_PER_TOKEN`` 折算。只用于
  "实测之后新增了多少内容"这一增量，或厂商未回报用量时兜底。

不使用 tiktoken 之类的本地分词器：不同厂商分词不同，本地算出的绝对值与计费
用量仍是两套数，引入依赖换不来精确性。误差方向在阈值判断里是安全的——
估算偏保守（中英混排实际 token 通常更多）只会让压缩更早触发。

本模块是纯函数 + 无状态对象，不读配置、不写日志、可脱离运行时单测。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from langchain_core.messages import AIMessage, BaseMessage

from ..orchestration.messages import reasoning_of, text_of

#: 每条消息的结构开销（role 标记、分隔符等）。各家实现不同，取一个偏大的保守值：
#: 估多会在阈值处提前触发一次压缩，估少会漏触发直达 provider 上限。
MESSAGE_STRUCTURE_TOKENS = 4


@runtime_checkable
class TokenEstimator(Protocol):
    """文本 → token 的估算接口（可替换实现）。"""

    def estimate_tokens(self, text: str) -> int:
        """返回该文本的估算 token 数。"""
        ...


@dataclass(frozen=True)
class CharRatioEstimator:
    """按字符数折算 token 的默认估算器。

    Args:
        chars_per_token: 每个 token 对应的字符数。取 ``Settings.agent_token_chars_per_token``，
            与单轮预算（``server.limits.TurnBudget``）共用同一系数，避免两套口径。
    """

    chars_per_token: float = 4.0

    def __post_init__(self) -> None:
        # 除零保护留在这里，而不是在每次调用处判断：构造后所有调用都安全。
        if self.chars_per_token <= 0:
            raise ValueError(f"chars_per_token 必须为正数，当前为 {self.chars_per_token!r}")

    def estimate_tokens(self, text: str) -> int:
        """字符数除以系数，向上取整（宁可高估）。"""
        if not text:
            return 0
        return max(int(len(text) / self.chars_per_token + 0.999), 1)


def message_text_for_counting(message: BaseMessage) -> str:
    """把一条消息摊平成参与计量的文本。

    计入：正文、思考链、工具调用名与参数、工具结果正文、工具名。
    不计入：``id``、``response_metadata``、``usage_metadata``——这些不进请求体。
    """
    parts: list[str] = [text_of(message)]
    reasoning = reasoning_of(message)
    if reasoning:
        parts.append(reasoning)
    if isinstance(message, AIMessage):
        for call in message.tool_calls or []:
            parts.append(str(call.get("name") or ""))
            parts.append(json.dumps(call.get("args") or {}, ensure_ascii=False))
    name = getattr(message, "name", None)
    if isinstance(name, str) and name:
        parts.append(name)
    return "\n".join(part for part in parts if part)


def message_tokens(message: BaseMessage, estimator: TokenEstimator) -> int:
    """单条消息的估算 token（结构开销固定计入）。"""
    return estimator.estimate_tokens(message_text_for_counting(message)) + MESSAGE_STRUCTURE_TOKENS


def messages_tokens(messages: list[BaseMessage], estimator: TokenEstimator) -> int:
    """一批消息的估算 token 总数。"""
    return sum(message_tokens(message, estimator) for message in messages)


def measured_prompt_tokens(message: BaseMessage) -> int | None:
    """取一条 AI 消息记录的实测 prompt token 数；没有则返回 ``None``。

    不同 LangChain 版本字段名有 ``input_tokens`` / ``prompt_tokens`` 两种写法，
    两者都接受；值必须为正整数，``0`` 视为"未回报"（部分兼容端点会填 0）。
    """
    if not isinstance(message, AIMessage):
        return None
    usage: Any = getattr(message, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None
    for key in ("input_tokens", "prompt_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


@dataclass(frozen=True)
class PromptUsage:
    """最近一次实测用量及其位置。

    Attributes:
        measured: 实测 prompt token 数。
        index: 该 AI 消息在消息列表里的下标（其后新增内容从 ``index + 1`` 起算）。
    """

    measured: int
    index: int


def last_prompt_usage(messages: list[BaseMessage]) -> PromptUsage | None:
    """找出最近一条带实测用量的 AI 消息。"""
    for index in range(len(messages) - 1, -1, -1):
        measured = measured_prompt_tokens(messages[index])
        if measured is not None:
            return PromptUsage(measured=measured, index=index)
    return None


def prompt_tokens_with_pending(
    messages: list[BaseMessage],
    estimator: TokenEstimator,
    pending: list[BaseMessage] | None = None,
) -> tuple[int, bool]:
    """估算"下一次请求的 prompt 总量"。

    组装口径与阈值公式一致：``最近一次实测 + 其后新增内容估算 + 待发送内容估算``。
    实测值本身已包含当时发送的全部历史，因此只补其后的增量，不重复累加全量。

    Args:
        messages: 已持久化的历史。
        estimator: 估算器。
        pending: 尚未写入 checkpoint 的消息（本轮用户输入）。

    Returns:
        ``(估算 token, 是否含实测基准)``。无实测基准时按全量估算，第二个值为
        ``False``——调用方据此判断该不该自动触发（无实测基准时不自动触发）。
    """
    usage = last_prompt_usage(messages)
    if usage is None:
        tail = list(messages) + list(pending or [])
        return messages_tokens(tail, estimator), False
    tail_messages = list(messages[usage.index + 1 :]) + list(pending or [])
    return usage.measured + messages_tokens(tail_messages, estimator), True
