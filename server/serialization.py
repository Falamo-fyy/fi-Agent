"""会话历史的序列化：把 LangChain 消息收敛成前端渲染所需的最小 JSON 形态。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fiagent.compaction.view import is_checkpoint_message
from fiagent.guardrails.path_sanitize import SanitizeMode, sanitize_args, sanitize_paths
from fiagent.skills.registry import is_skill_injection, strip_skill_injection
from server.runner import TOOL_RESULT_MAX_CHARS, reasoning_of, text_of


def serialize_messages(
    messages: list[Any],
    *,
    root: Path | None = None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
    stats_by_message: Mapping[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """把 LangChain 消息列表收敛成前端渲染所需的最小 JSON 形态。

    ``root`` / ``mode`` 用于清洗存量文本：历史消息是写入时落库的，不会经过工具中间件，
    旧版本存的物理路径只能在这一层抹掉。用户自己输入的内容不做处理——那是用户的原话，
    改写它会让历史与用户当时的输入不一致，也不属于服务器信息泄露。

    ``stats_by_message`` 是每轮模型 / 输出速度（按消息 id 索引）：命中时挂在对应的
    助手消息上，刷新页面后气泡底部仍能显示这一行；没有记录的旧消息就不带该字段。
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    items: list[dict[str, Any]] = []
    for message in messages:
        if is_checkpoint_message(message):
            # 压缩注入的 checkpoint 是给模型看的历史摘要，不是用户说过的话。
            # 原样展示会把一大段英文模板塞进对话；压缩事实改由 compaction 事件
            # 与 /compact 的收尾文本告知。
            continue
        if isinstance(message, HumanMessage):
            raw = text_of(message)
            stripped = strip_skill_injection(raw)
            if is_skill_injection(raw) and not stripped.strip():
                # 纯注入消息（自动加载 / 无原始文本）不是用户说过的话；整条跳过
                # 可避免空气泡。
                continue
            # 命中 Skill 的那轮用户消息含注入块；历史里只还原用户的原始斜杠命令。
            items.append({"role": "user", "content": stripped})
        elif isinstance(message, AIMessage):
            item: dict[str, Any] = {
                "role": "assistant",
                "content": sanitize_paths(
                    text_of(message), root, mode, layer="history.assistant"
                ),
            }
            reasoning = reasoning_of(message)
            if reasoning:
                item["reasoning"] = sanitize_paths(
                    reasoning, root, mode, layer="history.reasoning"
                )
            tool_calls = [
                {
                    "id": call.get("id", ""),
                    "name": call.get("name", ""),
                    "args": sanitize_args(
                        call.get("args", {}), root, mode, layer="history.tool_args"
                    ),
                }
                for call in (message.tool_calls or [])
                if isinstance(call, dict)
            ]
            if tool_calls:
                item["tool_calls"] = tool_calls
            stats = (stats_by_message or {}).get(str(getattr(message, "id", "") or ""))
            if stats:
                item["stats"] = stats
            items.append(item)
        elif isinstance(message, ToolMessage):
            content = sanitize_paths(text_of(message), root, mode, layer="history.tool_result")
            items.append(
                {
                    "role": "tool",
                    "name": getattr(message, "name", "") or "tool",
                    "tool_call_id": getattr(message, "tool_call_id", "") or "",
                    "content": content[:TOOL_RESULT_MAX_CHARS],
                    "is_error": getattr(message, "status", "success") == "error",
                }
            )
    return items
