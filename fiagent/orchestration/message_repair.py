"""历史消息修复：保证每个 ``tool_call`` 后面都紧跟对应的 ``tool_result``。

为什么要单独修：会话状态是会话级的，客户端 abort、进程重启、同一会话并发提交
都可能把"模型已产出 tool_call、工具结果还没落盘"的中间态写进 checkpoint。
这条历史再发给 Anthropic 会被直接 400 拒绝——

    invalid params, tool call result does not follow tool call (2013)

而且因为坏消息已经持久化，之后每一轮都会在同一处失败，会话被永久毒化。
修复放在"发请求之前"而不是"写状态之后"：状态是追加式 reducer，改写中间位置
不可行；只要每次请求前把视图补成合法序列，存量坏会话也能自愈。
"""

from __future__ import annotations

from collections.abc import Iterable

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

#: 补位工具结果的正文：明确告诉模型这次调用没有结果，不要当成已执行。
MISSING_RESULT_TEXT = (
    "[tool_result missing] 上一次工具调用没有返回结果（会话在执行过程中被中断）。"
    "该调用视为未完成，不要假设它已经生效；需要时请重新调用。"
)


def declared_calls(message: AIMessage) -> list[tuple[str, str]]:
    """列出这条 AI 消息在**请求里实际声明**的工具调用（``(id, name)``）。

    必须同时看两处，否则配对判断与真正发出的载荷不一致：

    * ``tool_calls`` 字段；
    * ``content`` 里的 ``tool_use`` 块——流式回包把原始 block 列表放进
      ``content``，``langchain_anthropic`` 生成请求时**以 content 为准**，
      再补 ``tool_calls`` 中 content 里没有的 id。

    只看字段的后果：一条 ``tool_calls`` 被清空、``content`` 仍带 ``tool_use``
    的消息，会让下面把对应的真实 ``ToolMessage`` 误判成孤儿丢掉，请求反而从
    "合法"变成"``tool_use`` 后没有 ``tool_result``"，照样 400（2013）。
    """
    found: dict[str, str] = {}
    for call in message.tool_calls or []:
        call_id = str(call.get("id") or "")
        if call_id:
            found.setdefault(call_id, str(call.get("name") or ""))
    content = message.content
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            call_id = str(block.get("id") or "")
            if call_id:
                found.setdefault(call_id, str(block.get("name") or ""))
    return list(found.items())


def repair_tool_call_pairs(messages: Iterable[BaseMessage]) -> list[BaseMessage]:
    """返回"tool_call 与 tool_result 逐条配对"的消息副本。

    规则：

    * 发起调用的 AI 消息之后，缺少结果时补一条 ``status="error"`` 的
      :class:`ToolMessage`，位置紧跟在该 AI 消息之后（中间不能夹别的消息，
      Anthropic 要求 tool_result 在紧接着的下一条 user 消息里）。"发起过调用"
      按 :func:`declared_calls` 判定，既看 ``tool_calls`` 字段也看 ``content``
      里的 ``tool_use`` 块——后者才是真正决定请求内容的那一份；
    * 找不到对应调用的孤儿 ``ToolMessage`` 丢弃——它同样会让请求非法；
    * 一切正常时原样返回同一批对象，不复制、不改写。

    Args:
        messages: 待发送给模型的消息序列。

    Returns:
        新列表；元素仍是原消息对象（补位消息是新构造的）。
    """
    repaired: list[BaseMessage] = []
    pending: dict[str, str] = {}

    def flush() -> None:
        """把当前所有未应答的调用补成错误结果，并清空待配对表。"""
        for call_id, name in pending.items():
            repaired.append(
                ToolMessage(
                    content=MISSING_RESULT_TEXT,
                    tool_call_id=call_id,
                    name=name or "tool",
                    status="error",
                )
            )
        pending.clear()

    for message in messages:
        if isinstance(message, ToolMessage):
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id in pending:
                del pending[call_id]
                repaired.append(message)
            # 没有待配对的调用：孤儿结果会让请求非法，直接丢弃。
            continue
        if pending:
            flush()
        repaired.append(message)
        if isinstance(message, AIMessage):
            for call_id, name in declared_calls(message):
                pending[call_id] = name
    if pending:
        flush()
    return repaired
