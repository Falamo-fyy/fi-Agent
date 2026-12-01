"""触发阈值：全部为纯函数，不读配置、不访问存储。

阈值口径（与规格一致）::

    ceiling = context_window - max(context_window * buffer_ratio, buffer_min_tokens)

触发条件：``最近一次实测 prompt tokens + 其后新增内容估算 >= ceiling``。

数值示例（默认配置，200k 窗口）::

    max(200000 * 0.15, 16000) = 30000
    ceiling = 200000 - 30000 = 170000
    最近实测 input_tokens = 168000，其后新增（含本轮用户输入）估算 3500
    168000 + 3500 = 171500 >= 170000  →  触发

窗口未知（模型未配置 ``context_length``、provider 也不在能力表里）时
``ceiling`` 为 ``None``，**不做自动触发**：拿一个猜测的窗口去压缩，可能把本来
装得下的会话压掉，也可能压完仍然超长。手动与 overflow 补救不受此限制。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .constants import (
    AUTO_CONTEXT_WINDOW,
    DEFAULT_BUFFER_MIN_TOKENS,
    DEFAULT_BUFFER_RATIO,
)

#: 触发来源。``auto`` 由阈值判定，``manual`` 来自 ``/compact`` 或 API，
#: ``overflow`` 来自 provider 的"过长"拒绝（每轮最多补救一次）。
CompactionTrigger = Literal["auto", "manual", "overflow"]

#: 判定结果码（写进日志与 SSE 事件，便于统计"为什么没压"）。
DecisionReason = Literal[
    "manual",
    "overflow",
    "auto_disabled",
    "window_unknown",
    "ceiling_not_positive",
    "no_measured_baseline",
    "threshold_reached",
    "below_threshold",
]


def resolve_ceiling(
    context_window: int | None,
    buffer_ratio: float = DEFAULT_BUFFER_RATIO,
    buffer_min_tokens: int = DEFAULT_BUFFER_MIN_TOKENS,
) -> int | None:
    """按公式算出可用输入上限；窗口未知或非正时返回 ``None``。

    ``buffer_ratio`` 与 ``buffer_min_tokens`` 允许为 0（只保留一种预算），
    两者都为 0 时 ceiling 等于窗口本身——这是合法配置，只是不留余量。
    """
    if context_window is None or context_window <= 0:
        return None
    if context_window == AUTO_CONTEXT_WINDOW:
        return None
    buffer = max(int(context_window * max(buffer_ratio, 0.0)), max(buffer_min_tokens, 0))
    ceiling = context_window - buffer
    return ceiling if ceiling > 0 else None


@dataclass(frozen=True)
class CompactionThresholds:
    """一次判定所需的阈值参数（由配置层构造）。"""

    context_window: int | None
    buffer_ratio: float = DEFAULT_BUFFER_RATIO
    buffer_min_tokens: int = DEFAULT_BUFFER_MIN_TOKENS

    @property
    def ceiling(self) -> int | None:
        """触发阈值；``None`` 表示窗口未知或不可用。"""
        return resolve_ceiling(self.context_window, self.buffer_ratio, self.buffer_min_tokens)


@dataclass(frozen=True)
class CompactionDecision:
    """判定结果。

    Attributes:
        should: 是否应执行压缩。
        reason: 机读原因码。
        ceiling: 本次使用的阈值（``None`` 表示窗口未知）。
        estimated_tokens: 本次估算的 prompt 总量。
        has_measured_baseline: 是否建立在实测用量之上（``False`` 时不做自动触发）。
    """

    should: bool
    reason: DecisionReason
    ceiling: int | None
    estimated_tokens: int
    has_measured_baseline: bool


def decide_compaction(
    *,
    thresholds: CompactionThresholds,
    estimated_tokens: int,
    has_measured_baseline: bool,
    auto_enabled: bool,
    trigger: CompactionTrigger = "auto",
) -> CompactionDecision:
    """综合触发来源、开关与阈值给出结论。"""
    ceiling = thresholds.ceiling
    if trigger in ("manual", "overflow"):
        return CompactionDecision(
            should=True,
            reason=trigger,
            ceiling=ceiling,
            estimated_tokens=estimated_tokens,
            has_measured_baseline=has_measured_baseline,
        )
    if not auto_enabled:
        return CompactionDecision(
            should=False,
            reason="auto_disabled",
            ceiling=ceiling,
            estimated_tokens=estimated_tokens,
            has_measured_baseline=has_measured_baseline,
        )
    if ceiling is None:
        return CompactionDecision(
            should=False,
            reason="window_unknown",
            ceiling=None,
            estimated_tokens=estimated_tokens,
            has_measured_baseline=has_measured_baseline,
        )
    if not has_measured_baseline:
        # 没有实测基准时，估算是"全量字符折算"，误差会随历史线性放大；
        # 用它触发压缩可能出现"压完还是超、或者本来没超被压掉"，故不自动触发。
        return CompactionDecision(
            should=False,
            reason="no_measured_baseline",
            ceiling=ceiling,
            estimated_tokens=estimated_tokens,
            has_measured_baseline=False,
        )
    should = estimated_tokens >= ceiling
    return CompactionDecision(
        should=should,
        reason="threshold_reached" if should else "below_threshold",
        ceiling=ceiling,
        estimated_tokens=estimated_tokens,
        has_measured_baseline=True,
    )
