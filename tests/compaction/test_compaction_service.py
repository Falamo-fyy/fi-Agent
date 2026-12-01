"""压缩服务测试：用假模型与列表存储跑完整编排（不联网、不启动图）。

覆盖：自动触发 → 摘要 → 注入、手动压缩、auto=false、模板不合规重试、
二次压缩走增量指令、请求过长逐级降级、失败不影响调用方、挂起态跳过。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from fiagent.compaction.constants import CHECKPOINT_MARKER_KEY
from fiagent.compaction.service import CompactionService, resolve_summary_model
from fiagent.compaction.view import compacted_view, is_checkpoint_message
from fiagent.config import Settings
from tests.support import ScriptedChatModel

SUMMARY = """## Objective
- 分析构建脚本并给出改造建议

## Requirements
- (none)

## Decisions
- (none)

## Work State
### Completed
- (none)

### Active
- 分析中

### Blocked
- (none)

## Next Move
1. 继续分析

## Relevant Files
- `scripts/build.sh`: 构建入口

## Important Context
- (none)"""


class ListStore:
    """最小 HistoryStore：断言读写与挂起态行为。"""

    def __init__(self, messages: list[BaseMessage], *, pending: bool = False, fail_append: bool = False) -> None:
        self.messages = list(messages)
        self.pending = pending
        self.fail_append = fail_append
        self.append_calls = 0

    def history(self) -> list[BaseMessage]:
        return list(self.messages)

    def has_pending_interrupt(self) -> bool:
        return self.pending

    def append(self, message: BaseMessage) -> None:
        self.append_calls += 1
        if self.fail_append:
            raise RuntimeError("磁盘不可写")
        self.messages.append(message)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "compaction_context_window_tokens": 200_000,
        "compaction_keep_tokens": 1_000,
        "compaction_auto": True,
    }
    base.update(overrides)
    return Settings(**base)


def _history(rounds: int = 3, size: int = 3_000, usage: int | None = 199_000) -> list[BaseMessage]:
    """构造 rounds 轮交换；最后一轮 AI 带上实测 prompt 用量。"""
    messages: list[BaseMessage] = []
    for index in range(rounds):
        messages.append(HumanMessage(content=f"第{index + 1}轮提问"))
        messages.append(AIMessage(content="y" * size))
    if usage is not None:
        messages[-1] = AIMessage(
            content="y" * size,
            usage_metadata={"input_tokens": usage, "output_tokens": 10, "total_tokens": usage + 10},
        )
    return messages


def _model(script: list[AIMessage] | None = None) -> ScriptedChatModel:
    return ScriptedChatModel(script=script or [AIMessage(content=SUMMARY)])


class _OverflowChatModel(ScriptedChatModel):
    """前 ``fails`` 次调用以"输入过长"失败，之后返回脚本内容。"""

    fails: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fails > 0:
            self.fails -= 1
            self.seen_messages.append(list(messages))
            raise RuntimeError(
                "Error code: 400 - This model's maximum context length is 128000 tokens."
            )
        return super()._generate(messages, stop, run_manager, **kwargs)


# --------------------------------------------------------------------- 自动触发
def test_auto_compaction_writes_checkpoint_and_view_filters_history() -> None:
    store = ListStore(_history())
    model = _model()
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )

    assert outcome.compacted and outcome.reason == "ok"
    assert outcome.trigger == "auto"
    assert outcome.summarized_messages == 2
    assert outcome.kept_messages == 4
    assert outcome.tokens_before >= 199_000
    assert outcome.summary.startswith("## Objective")
    assert outcome.event()["summary"].startswith("## Objective")

    checkpoint = store.messages[-1]
    assert is_checkpoint_message(checkpoint)
    content = checkpoint.content if isinstance(checkpoint.content, str) else ""
    assert "<conversation-checkpoint>" in content
    assert "## Objective" in content
    assert "第3轮提问" in content
    assert "第1轮提问" not in content
    metadata = checkpoint.additional_kwargs[CHECKPOINT_MARKER_KEY]
    assert metadata["trigger"] == "auto" and metadata["strategy"] == "summary"

    assert compacted_view(store.messages) == [checkpoint]

    # 下一轮：只发 checkpoint + 新消息
    store.messages.append(HumanMessage(content="继续"))
    assert compacted_view(store.messages) == [checkpoint, store.messages[-1]]


def test_below_threshold_is_skipped_without_calling_model() -> None:
    store = ListStore(_history(usage=10_000))
    model = _model()
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "skipped" and outcome.reason == "below_threshold"
    assert model.seen_messages == [] and store.append_calls == 0


def test_auto_disabled_skips_auto_but_allows_manual() -> None:
    store = ListStore(_history())
    model = _model()
    service = CompactionService(_settings(compaction_auto=False))

    auto = service.maybe_compact(store, model=model, model_id="openai:gpt-4o-mini")
    assert auto.status == "skipped" and auto.reason == "auto_disabled"
    assert store.append_calls == 0

    manual = service.compact(store, model=model, model_id="openai:gpt-4o-mini")
    assert manual.compacted and manual.trigger == "manual"


def test_pending_interrupt_skips_compaction() -> None:
    """挂起态写 checkpoint 会清空 interrupt，必须跳过。"""
    store = ListStore(_history(), pending=True)
    model = _model()
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "skipped" and outcome.reason == "pending_interrupt"
    assert model.seen_messages == []


def test_nothing_to_compress_when_history_fits_keep_budget() -> None:
    store = ListStore(_history(rounds=1, size=100))
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=_model(), model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "skipped" and outcome.reason == "nothing_to_compress"


# --------------------------------------------------------------------- 模板与重试
def test_template_violation_retries_once_with_reminder() -> None:
    store = ListStore(_history())
    model = _model([AIMessage(content="好的，我总结一下：用户在做构建改造。"), AIMessage(content=SUMMARY)])
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.compacted and outcome.attempts == 2
    # 第二次请求里带着提醒文案
    last_prompt = "\n".join(str(message.content) for message in model.seen_messages[-1])
    assert "未按模板返回" in last_prompt


def test_template_violation_after_retry_fails_without_touching_history() -> None:
    store = ListStore(_history())
    model = _model([AIMessage(content="随便说点什么")])
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "failed" and outcome.reason == "template_violation"
    assert store.append_calls == 0 and len(store.messages) == 6


def test_incremental_compaction_uses_merge_instruction() -> None:
    previous = HumanMessage(
        content="<conversation-checkpoint>旧摘要</conversation-checkpoint>",
        additional_kwargs={CHECKPOINT_MARKER_KEY: {"version": 1, "trigger": "auto"}},
    )
    store = ListStore([previous, *_history()])
    model = _model()
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.compacted
    prompt = str(model.seen_messages[-1][-1].content)
    assert "把上面的 checkpoint 合并更新为一份总摘要" in prompt


# --------------------------------------------------------------------- 过长降级
def test_overflow_shrinks_and_degrades_until_it_fits() -> None:
    store = ListStore(_history())
    model = _OverflowChatModel(script=[AIMessage(content=SUMMARY)], fails=2)
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.compacted
    assert outcome.attempts == 3
    # 第 3 次尝试 = 缩比阶梯第 2 级（0.7 / DROP_TOOL_OUTPUT）
    assert outcome.level == 2


def test_overflow_exhausted_fails_cleanly() -> None:
    store = ListStore(_history())
    model = _OverflowChatModel(script=[AIMessage(content=SUMMARY)], fails=10)
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=model, model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "failed" and outcome.reason == "request_too_long"
    assert store.append_calls == 0


def test_write_failure_is_reported_not_raised() -> None:
    store = ListStore(_history(), fail_append=True)
    outcome = CompactionService(_settings()).maybe_compact(
        store, model=_model(), model_id="openai:gpt-4o-mini"
    )
    assert outcome.status == "failed" and outcome.reason == "write_failed"


# --------------------------------------------------------------------- 模型选择
def test_summary_model_falls_back_when_configuration_is_invalid() -> None:
    session_model = _model()
    settings = _settings(compaction_model="unknownprovider:whatever")
    model, model_id = resolve_summary_model(settings, session_model, "openai:gpt-4o-mini")
    assert model is session_model and model_id == "openai:gpt-4o-mini"
