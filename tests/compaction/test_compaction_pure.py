"""压缩纯函数层测试：阈值、切分、转写、模板、视图。

全部不启动 Agent、不访问网络与存储，验证"可脱离运行时单测"这一约束。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fiagent.compaction.errors import TemplateViolation
from fiagent.compaction.templates import (
    DEFAULT_TEMPLATE,
    FINAL_INSTRUCTION,
    INCREMENTAL_INSTRUCTION,
    TEMPLATE_BODY,
    TEMPLATE_RULES,
    build_checkpoint_text,
    resolve_template,
    strip_wrapper_tags,
)
from fiagent.compaction.threshold import CompactionThresholds, decide_compaction, resolve_ceiling
from fiagent.compaction.transcript import group_exchanges, render_transcript, split_tail
from fiagent.compaction.constants import TranscriptLevel
from fiagent.compaction.view import compacted_view, is_checkpoint_message, last_checkpoint_index
from fiagent.session.tokens import CharRatioEstimator

EST = CharRatioEstimator(chars_per_token=1.0)


def _long_turn(user: str, size: int) -> list:
    """一轮交换：用户问一句 + 模型回一段长文本。"""
    return [HumanMessage(content=user), AIMessage(content="x" * size)]


def _history(rounds: int = 3, size: int = 1200) -> list:
    messages: list = []
    for index in range(rounds):
        messages.extend(_long_turn(f"第{index + 1}轮提问", size))
    return messages


# --------------------------------------------------------------------- 阈值
def test_ceiling_matches_spec_example() -> None:
    """200k 窗口 + 15% / 16k 下限 → ceiling = 170000。"""
    assert resolve_ceiling(200_000, 0.15, 16_000) == 170_000


def test_ceiling_uses_absolute_floor_for_small_windows() -> None:
    """32k 窗口：比例只给 4.8k，取 16k 下限。"""
    assert resolve_ceiling(32_000, 0.15, 16_000) == 16_000


def test_ceiling_is_none_when_window_unknown() -> None:
    assert resolve_ceiling(None, 0.15, 16_000) is None
    assert resolve_ceiling(0, 0.15, 16_000) is None


def test_decision_triggers_at_threshold() -> None:
    thresholds = CompactionThresholds(context_window=200_000)
    hit = decide_compaction(
        thresholds=thresholds,
        estimated_tokens=171_500,
        has_measured_baseline=True,
        auto_enabled=True,
    )
    assert hit.should and hit.reason == "threshold_reached" and hit.ceiling == 170_000
    miss = decide_compaction(
        thresholds=thresholds,
        estimated_tokens=169_999,
        has_measured_baseline=True,
        auto_enabled=True,
    )
    assert not miss.should and miss.reason == "below_threshold"


def test_decision_requires_measured_baseline_and_window() -> None:
    thresholds = CompactionThresholds(context_window=200_000)
    assert decide_compaction(
        thresholds=thresholds,
        estimated_tokens=999_999,
        has_measured_baseline=False,
        auto_enabled=True,
    ).reason == "no_measured_baseline"
    unknown = decide_compaction(
        thresholds=CompactionThresholds(context_window=None),
        estimated_tokens=999_999,
        has_measured_baseline=True,
        auto_enabled=True,
    )
    assert unknown.reason == "window_unknown" and not unknown.should


def test_auto_disabled_blocks_only_auto() -> None:
    thresholds = CompactionThresholds(context_window=200_000)
    assert decide_compaction(
        thresholds=thresholds,
        estimated_tokens=1,
        has_measured_baseline=True,
        auto_enabled=False,
    ).reason == "auto_disabled"
    manual = decide_compaction(
        thresholds=thresholds,
        estimated_tokens=1,
        has_measured_baseline=True,
        auto_enabled=False,
        trigger="manual",
    )
    assert manual.should and manual.reason == "manual"


# --------------------------------------------------------------------- 尾部分割
def test_split_tail_keeps_latest_turn_and_never_splits_tool_pair() -> None:
    messages = [
        HumanMessage(content="u1"),
        AIMessage(content="a1", tool_calls=[{"name": "file_view", "args": {}, "id": "c1"}]),
        ToolMessage(content="r1", tool_call_id="c1", name="file_view"),
        HumanMessage(content="u2"),
        AIMessage(content="a2"),
    ]
    split = split_tail(messages, keep_tokens=1, estimator=EST)
    # 最新一轮（u2 + a2）必须完整保留，且保留区不能以 tool_result 开头
    assert [type(message).__name__ for message in split.tail] == ["HumanMessage", "AIMessage"]
    assert split.boundary == "user"
    # 压缩区里 tool_call 与 tool_result 仍成对
    assert [type(message).__name__ for message in split.head] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
    ]


def test_split_tail_reports_nothing_to_compress_when_history_short() -> None:
    messages = _history(rounds=1, size=10)
    split = split_tail(messages, keep_tokens=10_000, estimator=EST)
    assert not split.compressible
    assert split.boundary == "none"


def test_group_exchanges_counts_user_turns() -> None:
    assert len(group_exchanges(_history(rounds=3))) == 3


# --------------------------------------------------------------------- 转写
def test_transcript_levels_degrade_information() -> None:
    messages = [
        HumanMessage(content="用户问题"),
        AIMessage(content="助手回答" * 50, tool_calls=[{"name": "shell", "args": {"command": "ls"}, "id": "c1"}]),
        ToolMessage(content="工具输出" * 100, tool_call_id="c1", name="shell"),
    ]
    full = render_transcript(messages, TranscriptLevel.TRUNCATE_TOOL_OUTPUT, tool_output_chars=10)
    dropped = render_transcript(messages, TranscriptLevel.DROP_TOOL_OUTPUT, tool_output_chars=10)
    users_only = render_transcript(messages, TranscriptLevel.USER_TEXT_ONLY, tool_output_chars=10)
    omitted = render_transcript(messages, TranscriptLevel.OMIT_OLDER, tool_output_chars=10)

    assert "工具输出" in full and "已截断" in full
    assert "输出已省略" in dropped and "工具输出" not in dropped.replace("输出已省略", "")
    assert "助手回答" not in users_only and "用户问题" in users_only
    assert "用户问题" in omitted


def test_transcript_omit_older_keeps_latest_and_counts_omitted() -> None:
    messages = _history(rounds=3, size=10)
    text = render_transcript(messages, TranscriptLevel.OMIT_OLDER)
    assert text.startswith("[2 older exchanges omitted]")
    assert "第3轮提问" in text
    assert "第1轮提问" not in text


# --------------------------------------------------------------------- 模板
def test_first_prompt_order_follows_spec() -> None:
    prompt = DEFAULT_TEMPLATE.build_prompt(incremental=False)
    positions = [
        prompt.index(DEFAULT_TEMPLATE.task_instruction),
        prompt.index(DEFAULT_TEMPLATE.exclusion_rule),
        prompt.index(TEMPLATE_BODY),
        prompt.index(TEMPLATE_RULES),
        prompt.index(FINAL_INSTRUCTION),
    ]
    assert positions == sorted(positions)


def test_incremental_prompt_replaces_task_instruction() -> None:
    prompt = DEFAULT_TEMPLATE.build_prompt(incremental=True)
    assert INCREMENTAL_INSTRUCTION in prompt
    assert DEFAULT_TEMPLATE.task_instruction not in prompt
    # 其余四段不变
    assert TEMPLATE_BODY in prompt and TEMPLATE_RULES in prompt and FINAL_INSTRUCTION in prompt


def test_template_validation_rejects_nonconforming_replies() -> None:
    assert DEFAULT_TEMPLATE.validate("## Objective\n- x\n\n## Next Move\n1. y\n\n## Decisions\n- z")
    for bad in (
        "",
        "好的，我总结一下。",
        "<template>\n## Objective\n- x\n## Next Move\n1. y\n## Decisions\n- z\n</template>",
    ):
        with pytest.raises(TemplateViolation):
            DEFAULT_TEMPLATE.validate(bad)


def test_checkpoint_text_wraps_summary_and_recent_context() -> None:
    text = build_checkpoint_text("## Objective\n- x", "[user]\n继续")
    assert text.startswith("<conversation-checkpoint>")
    assert "<summary>\n## Objective\n- x\n</summary>" in text
    assert "<recent-context>\n[user]\n继续\n</recent-context>" in text
    assert text.endswith("</conversation-checkpoint>")


def test_strip_wrapper_tags_and_template_fallback(tmp_path) -> None:
    assert strip_wrapper_tags("<summary>\n正文\n</summary>") == "正文"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert resolve_template("default", broken).name == "default"
    custom = tmp_path / "custom.json"
    custom.write_text('{"name": "team", "rules": "团队规则"}', encoding="utf-8")
    resolved = resolve_template("default", custom)
    assert resolved.name == "team" and resolved.rules == "团队规则"


# --------------------------------------------------------------------- 视图
def test_compacted_view_filters_everything_before_checkpoint() -> None:
    from fiagent.compaction.constants import CHECKPOINT_MARKER_KEY

    checkpoint = HumanMessage(
        content="<conversation-checkpoint>…</conversation-checkpoint>",
        additional_kwargs={CHECKPOINT_MARKER_KEY: {"version": 1}},
    )
    messages = [HumanMessage(content="旧问题"), AIMessage(content="旧回答"), checkpoint, HumanMessage(content="新问题")]
    assert is_checkpoint_message(checkpoint)
    assert last_checkpoint_index(messages) == 2
    assert compacted_view(messages) == [checkpoint, messages[3]]


def test_compacted_view_is_noop_without_checkpoint() -> None:
    messages = [HumanMessage(content="问题")]
    assert compacted_view(messages) is messages
