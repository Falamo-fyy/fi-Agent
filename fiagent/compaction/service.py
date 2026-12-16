"""压缩服务：把纯函数与存储、模型串起来。主循环只调用这里的两个入口。

调用契约（唯一的对外接口）::

    outcome = service.maybe_compact(store, model=model, model_id=..., pending=[...])
    outcome = service.compact(store, model=model, model_id=..., trigger="manual")

``maybe_compact`` 判定阈值后决定是否压缩，``compact`` 无条件尝试（供 ``/compact``
与 overflow 补救使用）。两者都**不抛异常**：压缩失败必须不影响本轮对话，失败原因
通过 :class:`CompactionOutcome.reason` 与日志暴露。

首次与增量的区别：历史里已经存在 checkpoint 消息时走"合并更新"指令，否则走首轮
指令。判断依据是 :func:`fiagent.compaction.view.last_checkpoint_index`，不额外存状态。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

from ..config import Settings
from ..session.tokens import CharRatioEstimator, TokenEstimator, messages_tokens, prompt_tokens_with_pending
from .capabilities import ProviderCapabilities, describe_capabilities
from .constants import (
    CHECKPOINT_MARKER_KEY,
    CHECKPOINT_MARKER_VERSION,
    RECENT_CONTEXT_LEVEL,
    SHRINK_FACTORS,
    SHRINK_LEVELS,
    TEMPLATE_RETRY_LIMIT,
    TEMPLATE_RETRY_REMINDER,
    TranscriptLevel,
)
from .errors import CompactionError, ProviderUnsupported, RequestTooLong, TemplateViolation
from .store import HistoryStore, PendingInterruptError
from .strategy import CompactionRequest, Compactor, get_compactor
from .templates import SummaryTemplate, build_checkpoint_text, resolve_template
from .threshold import CompactionThresholds, decide_compaction
from .transcript import render_messages, render_transcript, split_tail
from .view import last_checkpoint_index

log = logging.getLogger(__name__)

#: 压缩结果状态。``skipped`` 是正常结果（没到阈值 / 无可压缩内容），不是错误。
CompactionStatus = Literal["compacted", "skipped", "failed"]


@dataclass(frozen=True)
class CompactionOutcome:
    """一次压缩尝试的结果（也用于 SSE ``compaction`` 事件载荷）。

    Attributes:
        status: ``compacted`` / ``skipped`` / ``failed``。
        trigger: 触发来源。
        reason: 机读原因码（阈值原因、错误 ``reason`` 或 ``ok``）。
        tokens_before: 压缩前估算的 prompt token。
        tokens_after: 压缩后 checkpoint 的估算 token。
        summarized_messages: 进入摘要的消息条数。
        kept_messages: 原样保留的消息条数。
        level: 最终使用的保真级别（0=原始消息结构）。
        attempts: 摘要模型调用次数（含模板重试与缩比重试）。
        message: 面向用户的简短说明（前端提示用）。
        summary: 摘要正文（Markdown）；仅 ``compacted`` 时有值，供页面折叠查看。
    """

    status: CompactionStatus
    trigger: str
    reason: str
    tokens_before: int = 0
    tokens_after: int = 0
    summarized_messages: int = 0
    kept_messages: int = 0
    level: int = 0
    attempts: int = 0
    message: str = ""
    summary: str = ""

    @property
    def compacted(self) -> bool:
        """是否真的写入了 checkpoint。"""
        return self.status == "compacted"

    def event(self) -> dict[str, Any]:
        """转成 SSE 事件（``type=compaction``）。"""
        payload: dict[str, Any] = {
            "type": "compaction",
            "status": self.status,
            "trigger": self.trigger,
            "reason": self.reason,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "summarized_messages": self.summarized_messages,
            "kept_messages": self.kept_messages,
            "level": self.level,
            "attempts": self.attempts,
        }
        if self.message:
            payload["message"] = self.message
        # 摘要正文只随 compacted 下发：失败 / 跳过时没有可信正文，原样回传空串只会
        # 让前端多一个"查看摘要"入口。字段名与前端 CompactionEvent.summary 对齐。
        if self.summary:
            payload["summary"] = self.summary
        return payload


def resolve_summary_model(
    settings: Settings,
    session_model: BaseChatModel,
    session_model_id: str = "",
    *,
    override: BaseChatModel | None = None,
    override_id: str = "",
) -> tuple[BaseChatModel, str]:
    """选出执行摘要的模型：显式覆盖 > ``COMPACTION_MODEL`` > 当前会话模型。

    ``COMPACTION_MODEL`` 解析失败（拼写错误、缺凭据、自定义模型 id）时回退当前
    会话模型并记 warning——压缩是后台能力，不应因为一个可选配置写错而整轮失败。
    """
    if override is not None:
        return override, override_id or str(getattr(override, "model_name", "") or "")
    target = (settings.compaction_model or "").strip()
    if not target:
        return session_model, session_model_id
    # 局部导入：config → 本模块 → factory 的模块级依赖会形成环。
    from ..orchestration.factory import build_model

    try:
        return build_model(settings, target), target
    except Exception as exc:  # noqa: BLE001 - 配置错误只降级，不影响对话
        log.warning("COMPACTION_MODEL=%r 解析失败，回退当前会话模型：%s", target, exc)
        return session_model, session_model_id


@dataclass(frozen=True)
class _AttemptPlan:
    """一次压缩请求的形态（级别 + 目标预算）。"""

    level: TranscriptLevel
    budget_tokens: int | None


class CompactionService:
    """压缩服务。

    Args:
        settings: 配置对象（阈值、保留预算、策略、模板 profile）。
        estimator: token 估算器；默认按 ``settings.agent_token_chars_per_token``。
        template: 摘要模板；默认按配置解析。
    """

    def __init__(
        self,
        settings: Settings,
        *,
        estimator: TokenEstimator | None = None,
        template: SummaryTemplate | None = None,
    ) -> None:
        self._settings = settings
        self._estimator = estimator or CharRatioEstimator(settings.agent_token_chars_per_token)
        self._template = template or resolve_template(
            settings.compaction_template_profile, settings.compaction_template_file
        )
        self._compactor: Compactor = get_compactor(settings.compaction_strategy)
        self._tail_tool_output_chars = settings.compaction_tail_tool_output_chars

    # ------------------------------------------------------------------ 对外入口
    def maybe_compact(
        self,
        store: HistoryStore,
        *,
        model: BaseChatModel,
        model_id: str = "",
        summary_model: BaseChatModel | None = None,
        summary_model_id: str = "",
        pending: list[BaseMessage] | None = None,
        trigger: str = "auto",
        callbacks: list[Any] | None = None,
    ) -> CompactionOutcome:
        """按阈值判定后决定是否压缩（``auto`` 路径）。

        Args:
            store: 历史读写适配。
            model: 当前会话模型（用于解析窗口能力）。
            model_id: 模型标识，仅用于能力解析与日志。
            summary_model: 已解析好的压缩专用模型实例；``None`` 时按配置解析。
            summary_model_id: 压缩专用模型标识。
            pending: 尚未写入 checkpoint 的本轮用户消息（计入阈值估算）。
            trigger: ``auto`` / ``manual`` / ``overflow``。
            callbacks: 轨迹 callback；压缩摘要请求同样纳入轨迹。

        Returns:
            :class:`CompactionOutcome`；不会抛异常。
        """
        return self._run(
            store,
            model=model,
            model_id=model_id,
            summary_model=summary_model,
            summary_model_id=summary_model_id,
            pending=pending,
            trigger=trigger,
            callbacks=callbacks,
        )

    def compact(
        self,
        store: HistoryStore,
        *,
        model: BaseChatModel,
        model_id: str = "",
        summary_model: BaseChatModel | None = None,
        summary_model_id: str = "",
        trigger: str = "manual",
        callbacks: list[Any] | None = None,
    ) -> CompactionOutcome:
        """无条件尝试压缩（跳过阈值判定，仍受挂起态与"无可压缩内容"约束）。"""
        return self._run(
            store,
            model=model,
            model_id=model_id,
            summary_model=summary_model,
            summary_model_id=summary_model_id,
            pending=None,
            trigger=trigger,
            callbacks=callbacks,
        )

    # ------------------------------------------------------------------ 主流程
    def _run(
        self,
        store: HistoryStore,
        *,
        model: BaseChatModel,
        model_id: str,
        summary_model: BaseChatModel | None,
        summary_model_id: str,
        pending: list[BaseMessage] | None,
        trigger: str,
        callbacks: list[Any] | None = None,
    ) -> CompactionOutcome:
        """判定 → 摘要 → 校验 → 注入，任一环节失败都收敛为 outcome。"""
        try:
            messages = store.history()
        except Exception as exc:  # noqa: BLE001 - 读历史失败按"无可压缩"处理
            log.warning("读取会话历史失败，跳过压缩：%s", exc)
            return self._skipped(trigger, "history_unavailable")
        if not messages:
            return self._skipped(trigger, "empty_history")
        if model is None:
            # 没有模型实例就没法发摘要请求（测试替身 / 最小上下文会出现）。
            # 明确跳过而不是让它失败成 provider_unsupported，日志里更好定位。
            return self._skipped(trigger, "model_unavailable")
        if store.has_pending_interrupt():
            # 挂起态写 checkpoint 会清空 interrupt 载荷，必须跳过（见 store 模块说明）。
            return self._skipped(trigger, "pending_interrupt")

        capabilities = describe_capabilities(
            model, model_id, override=self._settings.compaction_context_window_tokens
        )
        thresholds = CompactionThresholds(
            context_window=capabilities.context_window,
            buffer_ratio=self._settings.compaction_buffer_ratio,
            buffer_min_tokens=self._settings.compaction_buffer_min_tokens,
        )
        estimated, has_measured = prompt_tokens_with_pending(messages, self._estimator, pending)
        decision = decide_compaction(
            thresholds=thresholds,
            estimated_tokens=estimated,
            has_measured_baseline=has_measured,
            auto_enabled=self._settings.compaction_auto,
            trigger=trigger,  # type: ignore[arg-type]
        )
        if not decision.should:
            return self._skipped(trigger, decision.reason, tokens_before=estimated)

        if not self._compactor.available(capabilities):
            return self._failed(
                trigger,
                ProviderUnsupported.reason,
                tokens_before=estimated,
                message=f"当前模型不支持压缩策略 {self._compactor.name}",
            )

        split = split_tail(messages, self._settings.compaction_keep_tokens, self._estimator)
        if not split.compressible:
            return self._skipped(trigger, "nothing_to_compress", tokens_before=estimated)

        chosen_model, chosen_id = resolve_summary_model(
            self._settings,
            model,
            model_id,
            override=summary_model,
            override_id=summary_model_id,
        )
        incremental = last_checkpoint_index(messages) is not None

        try:
            summary, level, attempts = self._summarize(
                messages,
                model=chosen_model,
                capabilities=capabilities,
                incremental=incremental,
                ceiling=decision.ceiling,
                callbacks=callbacks,
            )
        except CompactionError as exc:
            attempts = int(getattr(exc, "attempts", 0))
            log.warning(
                "压缩失败 trigger=%s reason=%s model=%s attempts=%d：%s",
                trigger,
                exc.reason,
                chosen_id or model_id,
                attempts,
                exc.message or exc,
            )
            return self._failed(
                trigger,
                exc.reason,
                tokens_before=estimated,
                attempts=attempts,
                message=exc.message or str(exc),
            )

        checkpoint = self._build_checkpoint(
            summary=summary,
            head_count=len(split.head),
            tail=split.tail,
            trigger=trigger,
            level=level,
            tokens_before=estimated,
        )
        try:
            store.append(checkpoint)
        except PendingInterruptError:
            return self._skipped(trigger, "pending_interrupt", tokens_before=estimated)
        except Exception as exc:  # noqa: BLE001 - 写 checkpoint 失败不影响本轮对话
            log.warning("压缩 checkpoint 写入失败：%s", exc)
            return self._failed(trigger, "write_failed", tokens_before=estimated, message=str(exc))

        outcome = CompactionOutcome(
            status="compacted",
            trigger=trigger,
            reason="ok",
            tokens_before=estimated,
            tokens_after=messages_tokens([checkpoint], self._estimator),
            summarized_messages=len(split.head),
            kept_messages=len(split.tail),
            level=int(level),
            attempts=attempts,
            message=(
                f"上下文已压缩：{len(split.head)} 条历史转为摘要，"
                f"保留最近 {len(split.tail)} 条原文"
            ),
            summary=summary,
        )
        log.info(
            "上下文压缩完成 trigger=%s level=%d attempts=%d tokens %d→%d 消息 %d/%d",
            trigger,
            outcome.level,
            attempts,
            outcome.tokens_before,
            outcome.tokens_after,
            outcome.summarized_messages,
            outcome.kept_messages,
        )
        return outcome

    # ------------------------------------------------------------------ 摘要调用
    def _summarize(
        self,
        messages: list[BaseMessage],
        *,
        model: BaseChatModel,
        capabilities: ProviderCapabilities,
        incremental: bool,
        ceiling: int | None,
        callbacks: list[Any] | None = None,
    ) -> tuple[str, TranscriptLevel, int]:
        """按缩比阶梯请求摘要，返回 ``(正文, 级别, 调用次数)``。

        第一次按"完整会话原样"发送（复用上一轮的 prompt cache）；被 provider 判为
        过长后，按 :data:`SHRINK_FACTORS` 缩小目标预算并逐级降级转写。
        """
        prompt = self._template.build_prompt(incremental=incremental)
        attempts = 0
        last_error: CompactionError | None = None

        for plan in self._attempt_plans(ceiling):
            payload, level = self._payload(messages, plan)
            # 计数在调用之前递增：失败（过长）同样消耗一次尝试。
            attempts += 1
            try:
                text, retried = self._request_with_template_retry(
                    payload,
                    prompt,
                    model,
                    capabilities,
                    level,
                    plan,
                    incremental,
                    callbacks,
                )
                if retried:
                    attempts += 1
                return text, level, attempts
            except RequestTooLong as exc:
                last_error = exc
                log.info(
                    "压缩请求被判过长，降级重试 level=%d budget=%s",
                    int(level),
                    plan.budget_tokens,
                )
                continue
            except TemplateViolation as exc:
                exc.attempts = attempts  # type: ignore[attr-defined]
                log.warning("摘要未按模板作答（已重试一次），放弃本次压缩：%s", exc)
                raise

        error = last_error or RequestTooLong("压缩请求超过模型窗口，且缩比阶梯已耗尽")
        error.attempts = attempts  # type: ignore[attr-defined]
        raise error

    def _request_with_template_retry(
        self,
        payload: list[BaseMessage],
        prompt: str,
        model: BaseChatModel,
        capabilities: ProviderCapabilities,
        level: TranscriptLevel,
        plan: _AttemptPlan,
        incremental: bool,
        callbacks: list[Any] | None = None,
    ) -> tuple[str, bool]:
        """发一次摘要请求；模板不合规时追加提醒重试（最多一次）。

        重试只追加一条提醒消息，不重放模型的错误回复：模板提示词在策略层统一追加
        在末尾，把上一轮的坏输出塞回历史会让模型倾向于模仿它。

        Returns:
            ``(正文, 是否发生过重试)``。调用次数由调用方统计——在这里维护计数器
            会随异常丢失累计值（试过：缩比阶梯重试后 attempts 恒为 1）。
        """
        text = self._invoke(payload, prompt, model, capabilities, level, plan, incremental, callbacks)
        try:
            return self._template.validate(text), False
        except TemplateViolation:
            if TEMPLATE_RETRY_LIMIT <= 0:
                raise
        retry_payload = [*payload, HumanMessage(content=TEMPLATE_RETRY_REMINDER)]
        retried = self._invoke(
            retry_payload, prompt, model, capabilities, level, plan, incremental, callbacks
        )
        return self._template.validate(retried), True

    def _invoke(
        self,
        payload: list[BaseMessage],
        prompt: str,
        model: BaseChatModel,
        capabilities: ProviderCapabilities,
        level: TranscriptLevel,
        plan: _AttemptPlan,
        incremental: bool,
        callbacks: list[Any] | None = None,
    ) -> str:
        """调用具体策略（策略负责异常归类）。"""
        return self._compactor.compact(
            CompactionRequest(
                model=model,
                messages=payload,
                prompt=prompt,
                incremental=incremental,
                level=level,
                budget_tokens=plan.budget_tokens,
                capabilities=capabilities,
                callbacks=callbacks,
            )
        )

    def _attempt_plans(self, ceiling: int | None) -> list[_AttemptPlan]:
        """尝试计划：原样发送一次，其后按缩比阶梯降级。"""
        plans = [_AttemptPlan(level=TranscriptLevel.FULL, budget_tokens=None)]
        for factor, level in zip(SHRINK_FACTORS, SHRINK_LEVELS, strict=True):
            budget = int(ceiling * factor) if ceiling else None
            plans.append(_AttemptPlan(level=TranscriptLevel(level), budget_tokens=budget))
        return plans

    def _payload(
        self,
        messages: list[BaseMessage],
        plan: _AttemptPlan,
    ) -> tuple[list[BaseMessage], TranscriptLevel]:
        """按计划构造待发送内容（**不含模板提示词**，由策略统一追加）。

        ``FULL`` 级别发原始消息结构（先修复悬空 tool_call，避免 provider 400）；
        其余级别发文本记录，并在预算内自动选择"信息最多的可用级别"。
        """
        if plan.level == TranscriptLevel.FULL:
            # 局部导入：只在真正压缩时才需要消息修复，避免模块级耦合。
            from ..orchestration.message_repair import repair_tool_call_pairs

            return list(repair_tool_call_pairs(messages)), TranscriptLevel.FULL
        level = self._fit_level(messages, plan)
        text = render_transcript(messages, level, self._tail_tool_output_chars)
        return [HumanMessage(content=text)], level

    def _fit_level(self, messages: list[BaseMessage], plan: _AttemptPlan) -> TranscriptLevel:
        """在预算内选出保真度最高的级别（预算为空则用计划级别）。"""
        if plan.budget_tokens is None:
            return plan.level
        for candidate in (TranscriptLevel(value) for value in range(int(plan.level), 5)):
            text = render_transcript(messages, candidate, self._tail_tool_output_chars)
            if self._estimator.estimate_tokens(text) <= plan.budget_tokens:
                return candidate
        return TranscriptLevel.OMIT_OLDER

    # ------------------------------------------------------------------ 注入
    def _build_checkpoint(
        self,
        *,
        summary: str,
        head_count: int,
        tail: list[BaseMessage],
        trigger: str,
        level: TranscriptLevel,
        tokens_before: int,
    ) -> HumanMessage:
        """构造注入用的 checkpoint 消息（带标记，供视图过滤与历史跳过）。"""
        recent = render_messages(tail, RECENT_CONTEXT_LEVEL, self._tail_tool_output_chars)
        content = build_checkpoint_text(summary, recent or "(none)")
        metadata = {
            "version": CHECKPOINT_MARKER_VERSION,
            "trigger": trigger,
            "level": int(level),
            "tokens_before": tokens_before,
            "summarized_messages": head_count,
            "kept_messages": len(tail),
            "strategy": self._compactor.name,
            "template": self._template.name,
            "created_at": int(time.time()),
        }
        return HumanMessage(content=content, additional_kwargs={CHECKPOINT_MARKER_KEY: metadata})

    # ------------------------------------------------------------------ 结果构造
    @staticmethod
    def _skipped(trigger: str, reason: str, *, tokens_before: int = 0) -> CompactionOutcome:
        """正常跳过（调用方自行决定是否打点）。"""
        return CompactionOutcome(
            status="skipped",
            trigger=trigger,
            reason=reason,
            tokens_before=tokens_before,
        )

    @staticmethod
    def _failed(
        trigger: str,
        reason: str,
        *,
        tokens_before: int = 0,
        attempts: int = 0,
        message: str = "",
    ) -> CompactionOutcome:
        """失败（服务层已记日志，调用方只需决定是否下发给前端）。"""
        return CompactionOutcome(
            status="failed",
            trigger=trigger,
            reason=reason,
            tokens_before=tokens_before,
            attempts=attempts,
            message=message,
        )


def bind_compaction_service(settings: Settings) -> CompactionService:
    """按配置构造服务（Web / CLI 共用；不在模块级缓存实例）。"""
    return CompactionService(settings)
