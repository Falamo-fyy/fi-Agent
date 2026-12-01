"""压缩错误分类。

分类的目的不是"给用户看文案"，而是让调用方能区分处置方式，并且让失败可观测：

===================  ==========================  ==========================================
异常                 处置                         是否影响主流程
===================  ==========================  ==========================================
NotCompressible      跳过本次压缩（正常结果）      否
TemplateViolation    重试一次；仍失败则放弃本次    否
RequestTooLong       缩比 / 降级重试；耗尽后放弃   否
ProviderUnsupported  放弃（该 provider 无原生压缩） 否
===================  ==========================  ==========================================

所有异常都继承 :class:`CompactionError`，并带一个稳定的 ``reason`` 码，写进日志与
SSE ``compaction`` 事件的 ``reason`` 字段，便于按码统计失败分布。
"""

from __future__ import annotations


class CompactionError(Exception):
    """压缩失败的基类；``reason`` 是稳定的机读码。"""

    reason = "compaction_failed"

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.reason)
        self.message = message


class NotCompressible(CompactionError):
    """没有可压缩的内容（历史为空、全部落在保留区、或窗口未知）。

    这是**正常结果**，不是故障：调用方应静默跳过，不要记 error 级日志。
    """

    reason = "not_compressible"


class TemplateViolation(CompactionError):
    """模型回复不符合模板（空回复 / 缺标题 / 残留 ``<template>`` 标签）。"""

    reason = "template_violation"


class RequestTooLong(CompactionError):
    """压缩请求本身超过 provider 上限（缩比与降级阶梯耗尽后仍超）。"""

    reason = "request_too_long"


class ProviderUnsupported(CompactionError):
    """当前 provider / 模型不支持所选的压缩策略（如 native）。"""

    reason = "provider_unsupported"
