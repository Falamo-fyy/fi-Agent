"""消息文本提取：全仓唯一的「从消息里取可读文本」实现。

为什么单独成模块：同一份提取逻辑有三个消费者——SSE 事件流（``server.runner``）、
上下文压缩的转写（``fiagent.compaction.transcript``）、历史接口的序列化
（``server.app``）。放在 ``server/`` 里会让 ``fiagent/`` 反向依赖服务层，复制一份
又会让"思考块是否算正文"这类口径随修改漂移，因此下沉到这里。

约束：纯函数，无 I/O、无全局状态；只读 ``message.content``。
"""

from __future__ import annotations

from langchain_core.messages import AIMessageChunk, BaseMessage

#: 思考链的内容块类型。Anthropic 用 ``thinking``，部分 OpenAI 兼容端点用 ``reasoning``。
REASONING_BLOCK_TYPES: frozenset[str] = frozenset({"thinking", "reasoning"})


def text_of(message: BaseMessage | AIMessageChunk) -> str:
    """提取消息里的纯文本（兼容 str 与多块 content 两种形态）。

    只取 ``type == "text"`` 的块——思考块由 :func:`reasoning_of` 单独提取，
    不会混进最终回答，也不会混进压缩用的转写文本。
    """
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def reasoning_of(message: BaseMessage | AIMessageChunk) -> str:
    """提取消息里的思考链（扩展思考 / reasoning 内容块）。

    Anthropic 的扩展思考以 ``{"type": "thinking", "thinking": "..."}``
    内容块返回；部分 OpenAI 兼容端点用 ``{"type": "reasoning"}``。
    纯文本消息没有思考内容，返回空串。

    注意：流式下每个块是**增量片段**，调用方直接拼接即可；
    结束时会有一个只带 ``signature``、``thinking`` 为空的块，这里会被跳过。
    """
    content = message.content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") not in REASONING_BLOCK_TYPES:
            continue
        text = block.get("thinking") or block.get("reasoning") or block.get("text") or ""
        if text:
            parts.append(str(text))
    return "".join(parts)
