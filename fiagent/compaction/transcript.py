"""尾部分割与文本转写：纯函数，不访问存储、不调用模型。

两个职责被放在一起，是因为它们互为约束：切点决定"哪些消息原样保留"，转写决定
"被保留 / 被压缩的内容如何变成文本"。分开写会出现两处各自维护的"轮次"定义。

术语：
* **交换（exchange）**——从一条 user 消息起、到下一条 user 消息之前的一组消息。
  tool_call 与 tool_result 永远落在同一组内，因此按 exchange 切分天然不会拆散配对的
  tool_call / tool_result；
* **保留区（tail）**——从切分点到历史末尾的消息，原样注入 ``<recent-context>``；
* **压缩区（head）**——切分点之前的消息，进入摘要。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from ..orchestration.messages import text_of
from ..session.tokens import TokenEstimator, messages_tokens
from .constants import (
    OMITTED_EXCHANGES_TEMPLATE,
    RECENT_CONTEXT_LEVEL,
    TRANSCRIPT_ASSISTANT_TEXT_CHARS,
    TRANSCRIPT_TOOL_ARGS_CHARS,
    TRANSCRIPT_TOOL_OUTPUT_CHARS,
    TranscriptLevel,
)


@dataclass(frozen=True)
class TailSplit:
    """尾部分割结果。

    Attributes:
        head: 进入摘要的消息（压缩区）。
        tail: 原样保留的消息（保留区，序列化进 ``<recent-context>``）。
        boundary: 切点落点说明：``user`` 落在 user 边界 / ``shifted`` 因避免拆散
            工具配对而后移 / ``none`` 无可压缩内容。
    """

    head: list[BaseMessage] = field(default_factory=list)
    tail: list[BaseMessage] = field(default_factory=list)
    boundary: str = "none"

    @property
    def compressible(self) -> bool:
        """是否有可压缩的内容（压缩区非空）。"""
        return bool(self.head)


def _exchange_starts(messages: list[BaseMessage]) -> list[int]:
    """每条交换的起始下标（含首条消息）。"""
    starts: list[int] = []
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage) or index == 0:
            starts.append(index)
    return starts


def group_exchanges(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """按 user 消息切成交换序列（首段可能不以 user 开头，单独成组）。"""
    starts = _exchange_starts(messages)
    groups: list[list[BaseMessage]] = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(messages)
        groups.append(list(messages[start:end]))
    return groups


def split_tail(
    messages: list[BaseMessage],
    keep_tokens: int,
    estimator: TokenEstimator,
) -> TailSplit:
    """从末尾向前累计到 ``keep_tokens``，并把切点对齐到 user 边界。

    规则（按顺序应用）：

    1. 从末尾向前累计估算 token，累计到 ``keep_tokens`` 即停；
    2. **至少保留最新一轮**：累计点越过最后一条 user 消息时，切点回退到它；
    3. 切点对齐到最近的一条 user 消息，保证 tool_call 与 tool_result 不被拆开；
    4. 若历史里没有 user 消息（异常历史），把切点后移到第一条非 tool 消息，
       避免保留区以孤儿 tool_result 开头。

    Args:
        messages: 完整历史。
        keep_tokens: 保留区预算（token）。
        estimator: 估算器。

    Returns:
        :class:`TailSplit`；``head`` 为空表示没有可压缩内容。
    """
    if not messages:
        return TailSplit(boundary="none")

    accumulated = 0
    start = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        accumulated += messages_tokens([messages[index]], estimator)
        start = index
        if accumulated >= keep_tokens:
            break

    last_user = next(
        (index for index in range(len(messages) - 1, -1, -1) if isinstance(messages[index], HumanMessage)),
        None,
    )
    if last_user is not None and start > last_user:
        start = last_user

    user_boundary = next(
        (
            index
            for index in range(start, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )
    boundary = "user"
    if user_boundary is not None:
        start = user_boundary
    else:
        while start < len(messages) and isinstance(messages[start], ToolMessage):
            start += 1
        boundary = "shifted"

    if start <= 0:
        return TailSplit(head=[], tail=list(messages), boundary="none")
    return TailSplit(head=list(messages[:start]), tail=list(messages[start:]), boundary=boundary)


def _truncate(text: str, limit: int) -> str:
    """按字符截断并注明原始长度（截断点之外的信息用长度提示保留）。"""
    if limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}\n…（已截断，原长 {len(text)} 字符）"


def _render_assistant_text(message: AIMessage, level: TranscriptLevel) -> list[str]:
    """按级别渲染模型正文。``USER_TEXT_ONLY`` 及以上不保留模型正文。"""
    if level >= TranscriptLevel.USER_TEXT_ONLY:
        return []
    body = text_of(message).strip()
    if not body:
        return []
    if level >= TranscriptLevel.DROP_TOOL_OUTPUT:
        body = _truncate(body, TRANSCRIPT_ASSISTANT_TEXT_CHARS)
    return ["[assistant]", body]


def _render_tool_calls(message: AIMessage, level: TranscriptLevel) -> list[str]:
    """按级别渲染工具调用（保留工具名，参数按级别截断或省略）。"""
    if level >= TranscriptLevel.USER_TEXT_ONLY:
        return []
    lines: list[str] = []
    for call in message.tool_calls or []:
        name = str(call.get("name") or "tool")
        args = call.get("args") or {}
        rendered = ", ".join(f"{key}={value!r}" for key, value in args.items())
        if level >= TranscriptLevel.DROP_TOOL_OUTPUT:
            rendered = _truncate(rendered, TRANSCRIPT_TOOL_ARGS_CHARS)
        lines.append(f"[tool_call] {name}({rendered})")
    return lines


def _render_tool_result(
    message: ToolMessage,
    level: TranscriptLevel,
    tool_output_chars: int,
) -> list[str]:
    """按级别渲染工具结果：截断 → 只记长度并省略正文。"""
    if level >= TranscriptLevel.USER_TEXT_ONLY:
        return []
    name = getattr(message, "name", "") or "tool"
    body = text_of(message)
    if not body.strip():
        return []
    if level >= TranscriptLevel.DROP_TOOL_OUTPUT:
        return [f"[tool_result] {name}: 输出已省略（{len(body)} 字符）"]
    return [f"[tool_result] {name}", _truncate(body, tool_output_chars)]


def render_message(
    message: BaseMessage,
    level: TranscriptLevel = TranscriptLevel.FULL,
    tool_output_chars: int = TRANSCRIPT_TOOL_OUTPUT_CHARS,
) -> list[str]:
    """把一条消息渲染成文本行（思考链不计入转写）。"""
    if isinstance(message, HumanMessage):
        body = text_of(message).strip()
        return ["[user]", body] if body else []
    if isinstance(message, AIMessage):
        return [*_render_assistant_text(message, level), *_render_tool_calls(message, level)]
    if isinstance(message, ToolMessage):
        return _render_tool_result(message, level, tool_output_chars)
    body = text_of(message).strip()
    return [body] if body else []


def render_messages(
    messages: list[BaseMessage],
    level: TranscriptLevel = RECENT_CONTEXT_LEVEL,
    tool_output_chars: int = TRANSCRIPT_TOOL_OUTPUT_CHARS,
) -> str:
    """把一批消息渲染成连续文本（不分组、不加轮次标题）。

    用于 ``<recent-context>``：保留区按时间顺序原样记录，读者只需要顺序与角色。
    """
    lines: list[str] = []
    for message in messages:
        lines.extend(render_message(message, level, tool_output_chars))
    return "\n".join(line for line in lines if line is not None).strip()


def render_transcript(
    messages: list[BaseMessage],
    level: TranscriptLevel = TranscriptLevel.TRUNCATE_TOOL_OUTPUT,
    tool_output_chars: int = TRANSCRIPT_TOOL_OUTPUT_CHARS,
) -> str:
    """把完整历史渲染成带轮次标题的文本记录（压缩请求的降级形态）。

    级别 ``OMIT_OLDER`` 只保留最新一轮，并在开头留一行被省略的轮次数量，
    让摘要模型知道"这不是全部历史"，避免它把缺失当成"用户没说过"。
    """
    groups = group_exchanges(messages)
    if not groups:
        return ""
    omitted = 0
    if level >= TranscriptLevel.OMIT_OLDER and len(groups) > 1:
        omitted = len(groups) - 1
        groups = groups[-1:]
    lines: list[str] = []
    if omitted:
        lines.append(OMITTED_EXCHANGES_TEMPLATE.format(count=omitted))
    for position, group in enumerate(groups, start=1 + omitted):
        lines.append(f"### Exchange {position}")
        for message in group:
            lines.extend(render_message(message, level, tool_output_chars))
    return "\n".join(lines).strip()


def count_exchanges(messages: list[BaseMessage]) -> int:
    """历史包含的交换数量（压缩日志与事件里的统计口径）。"""
    return len(group_exchanges(messages))
