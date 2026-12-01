"""上下文压缩（compaction）。

分层（依赖方向自上而下，禁止反向）：

::

    service.py     编排：判定 → 请求摘要 → 校验 → 注入（唯一对外入口）
    strategy.py    策略接口与注册表（summary / native）
    store.py       历史读写适配（LangGraph checkpoint）+ 挂起态保护
    view.py        请求视图过滤（纯函数）
    transcript.py  尾部分割与文本转写（纯函数）
    threshold.py   阈值公式与触发判定（纯函数）
    templates.py   摘要模板与提示词拼装（逐字模板）
    capabilities.py provider 能力描述（窗口 / 原生压缩）
    overflow.py    "输入过长"错误识别（纯函数）
    constants.py   全部魔法数字与依据
    errors.py      错误分类

**本模块的 ``__init__`` 只导出轻量对象**（纯函数与错误类型）。``CompactionService``
需要显式 ``from fiagent.compaction.service import CompactionService`` 导入：服务层会
局部导入 ``factory`` 里的 ``build_model``，在包的 ``__init__`` 里导入会与
编排装配形成循环。

新增压缩策略：实现 ``strategy.Compactor`` 并 ``register_compactor``，不需改本文件。
新增语言/团队模板：``templates.TEMPLATE_PROFILES`` 增加 profile，或配
``COMPACTION_TEMPLATE_FILE`` 指向 JSON。
替换 token 估算器：构造 ``CompactionService(settings, estimator=...)`` 注入。
"""

from __future__ import annotations

from .constants import CHECKPOINT_MARKER_KEY, TranscriptLevel
from .errors import (
    CompactionError,
    NotCompressible,
    ProviderUnsupported,
    RequestTooLong,
    TemplateViolation,
)
from .templates import build_checkpoint_text, resolve_template, strip_wrapper_tags
from .threshold import CompactionThresholds, decide_compaction, resolve_ceiling
from .transcript import split_tail
from .view import compacted_view, is_checkpoint_message, last_checkpoint_index

__all__ = [
    "CHECKPOINT_MARKER_KEY",
    "CompactionError",
    "CompactionThresholds",
    "NotCompressible",
    "ProviderUnsupported",
    "RequestTooLong",
    "TemplateViolation",
    "TranscriptLevel",
    "build_checkpoint_text",
    "compacted_view",
    "decide_compaction",
    "is_checkpoint_message",
    "last_checkpoint_index",
    "resolve_ceiling",
    "resolve_template",
    "split_tail",
    "strip_wrapper_tags",
]
