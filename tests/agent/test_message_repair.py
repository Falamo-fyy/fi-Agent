"""工具调用配对修复测试（对应线上 400 ``tool call result does not follow tool call``）。

线上事故的形态：会话在执行工具时被中断，checkpoint 里留下一条只有 ``tool_calls``
没有 ``ToolMessage`` 的 AI 消息；之后每一轮模型调用都把这条坏历史重发，全部被
Anthropic 以 400 拒绝，会话再也无法继续。这里的断言都落在"发出去的消息序列
是否合法"上，而不是内部实现。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fiagent.config import Settings
from fiagent.orchestration.graph import build_graph
from fiagent.orchestration.message_repair import MISSING_RESULT_TEXT, repair_tool_call_pairs
from tests.support import ScriptedChatModel


def _ai_with_calls(*calls: tuple[str, str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {}, "id": call_id, "type": "tool_call"} for call_id, name in calls
        ],
    )


def _pairs(messages: list[Any]) -> list[tuple[str, str]]:
    """把消息序列压成 (角色, tool_call_id) 便于断言顺序。"""
    return [(getattr(m, "type", "?"), getattr(m, "tool_call_id", "") or "") for m in messages]


def test_missing_result_at_tail_is_filled() -> None:
    """历史末尾悬空的 tool_call：补一条错误结果，位置紧跟其后。"""
    history = [HumanMessage(content="hi"), _ai_with_calls(("call-1", "shell"))]

    repaired = repair_tool_call_pairs(history)

    assert _pairs(repaired) == [("human", ""), ("ai", ""), ("tool", "call-1")]
    filler = repaired[-1]
    assert isinstance(filler, ToolMessage)
    assert filler.status == "error"
    assert filler.content == MISSING_RESULT_TEXT
    assert filler.name == "shell"


def test_missing_result_in_middle_is_inserted_before_next_message() -> None:
    """悬空调用后面还有用户消息：补位必须插在两者之间，不能排到队尾。"""
    history = [
        _ai_with_calls(("call-1", "shell")),
        HumanMessage(content="换个问题"),
    ]

    repaired = repair_tool_call_pairs(history)

    assert _pairs(repaired) == [("ai", ""), ("tool", "call-1"), ("human", "")]


def test_parallel_calls_fill_only_the_missing_ones() -> None:
    """并行调用只补没结果的那条，已有结果的保持原对象。"""
    real_result = ToolMessage(content="ok", tool_call_id="call-1", name="file_view")
    history = [
        _ai_with_calls(("call-1", "file_view"), ("call-2", "shell")),
        real_result,
    ]

    repaired = repair_tool_call_pairs(history)

    assert _pairs(repaired) == [("ai", ""), ("tool", "call-1"), ("tool", "call-2")]
    assert repaired[1] is real_result
    assert isinstance(repaired[2], ToolMessage)
    assert repaired[2].status == "error"


def test_complete_history_is_returned_unchanged() -> None:
    """配对完整时不做任何增删。"""
    history = [
        HumanMessage(content="hi"),
        _ai_with_calls(("call-1", "shell")),
        ToolMessage(content="ok", tool_call_id="call-1"),
        AIMessage(content="done"),
    ]

    repaired = repair_tool_call_pairs(history)

    assert repaired == history
    assert all(a is b for a, b in zip(repaired, history, strict=True))


def test_orphan_tool_result_is_dropped() -> None:
    """没有对应调用的 tool_result 同样非法，必须丢弃。"""
    orphan = ToolMessage(content="stale", tool_call_id="call-gone")
    history = [HumanMessage(content="hi"), orphan, AIMessage(content="ok")]

    repaired = repair_tool_call_pairs(history)

    assert orphan not in repaired
    assert _pairs(repaired) == [("human", ""), ("ai", "")]


def test_content_block_tool_use_keeps_paired_result() -> None:
    """``content`` 带 ``tool_use`` 块、字段 ``tool_calls`` 为空时，真实结果不能丢。

    线上形态（2026-11-12 会话 u7-ee742229）：审批节点曾把 AI 消息的 ``tool_calls``
    改空而 ``content``（流式回包的 block 列表）原样保留。修复函数只按字段建待配对表，
    把紧随其后的两条真实 ``ToolMessage`` 判成孤儿丢掉，请求反而从合法变成
    "``tool_use`` 后没有 ``tool_result``"，模型 API 继续 400（2013）。
    """
    ai = AIMessage(
        content=[
            {"type": "text", "text": "先看可用的数据库连接。"},
            {"type": "tool_use", "id": "call-1", "name": "mcp__dbx__list", "input": {}},
        ],
        tool_calls=[],
    )
    result = ToolMessage(content="[approval] rejected", tool_call_id="call-1")

    repaired = repair_tool_call_pairs([ai, result])

    assert _pairs(repaired) == [("ai", ""), ("tool", "call-1")]
    assert repaired[-1] is result


def test_content_block_tool_use_without_result_is_filled() -> None:
    """``content`` 里的 ``tool_use`` 没有结果时同样要补位（不能只补字段里的调用）。"""
    ai = AIMessage(
        content=[{"type": "tool_use", "id": "call-2", "name": "mcp__dbx__list", "input": {}}],
        tool_calls=[],
    )

    repaired = repair_tool_call_pairs([ai])

    assert _pairs(repaired) == [("ai", ""), ("tool", "call-2")]
    assert repaired[-1].status == "error"


def test_graph_sends_repaired_history_to_model(tmp_path: Path) -> None:
    """图链路：存量坏历史也能自愈——模型实际收到的消息里没有悬空调用。"""
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
    )
    model = ScriptedChatModel(script=[AIMessage(content="修好了")])
    from fiagent.orchestration.runtime import build_checkpointer

    agent = build_graph(settings, model=model, checkpointer=build_checkpointer(settings))
    config = {"configurable": {"thread_id": "broken"}}

    # 先写入一条"只有 tool_call、没有结果"的历史，再发新提问。
    agent.update_state(config, {"messages": [_ai_with_calls(("call-1", "shell"))]})
    result = agent.invoke({"messages": [HumanMessage(content="继续")]}, config=config)

    sent = model.seen_messages[-1]
    tool_call_ids = [
        call["id"] for message in sent if isinstance(message, AIMessage) for call in message.tool_calls or []
    ]
    answered_ids = [
        message.tool_call_id for message in sent if isinstance(message, ToolMessage)
    ]
    assert tool_call_ids == answered_ids, "发给模型的历史里仍有未应答的 tool_call"
    assert result["messages"][-1].content == "修好了"
