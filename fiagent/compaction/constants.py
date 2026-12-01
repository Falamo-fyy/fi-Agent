"""压缩模块的常量与依据说明。

集中在此的原因：阈值比例、保留预算、缩比阶梯、降级阶梯都是"改了会影响成本与
行为"的数字。散落在函数签名默认值里，后人改一处忘一处；集中成常量并写明依据，
改动时只需要读这一个文件。

**本模块只放常量与纯数据，不放逻辑**（模板拼装在 :mod:`fiagent.compaction.templates`，
转写在 :mod:`fiagent.compaction.transcript`）。
"""

from __future__ import annotations

from enum import IntEnum

# --------------------------------------------------------------------------- 触发阈值
#: 预留缓冲区占窗口的比例。15% 的依据：
#: 一次工具循环（模型输出 + 若干工具结果）在长会话里实测可占 8k~25k token，
#: 15% 在 200k 窗口下留 30k，够容纳一轮完整工具循环且不需要立刻二次压缩；
#: 低于 10% 时，压缩后紧接着的一轮工具输出就可能再次触顶，形成连续压缩。
DEFAULT_BUFFER_RATIO = 0.15

#: 缓冲区下限（token）。16k 的依据：模型输出上限普遍在 4k~8k，工具循环通常在
#: 4 轮内收敛；小窗口模型（32k / 64k）按 15% 只留 4.8k / 9.6k，不足以放下一次
#: 工具循环，因此设绝对下限。大窗口（≥107k）时该下限不起作用，由比例决定。
DEFAULT_BUFFER_MIN_TOKENS = 16_000

#: 压缩后保留的最近原文预算（token）。15k 的依据：约等于 6k~7k 汉字或 300~500 行
#: 代码，足以覆盖"当前正在处理的那个文件与最近几次工具调用"；更大会让压缩请求
#: 本身更长（压缩成本上升），更小会让模型丢失正在编辑的文件上下文。
DEFAULT_KEEP_TOKENS = 15_000

#: ``COMPACTION_CONTEXT_WINDOW_TOKENS`` 未配置（0）时启用自动解析。
AUTO_CONTEXT_WINDOW = 0

# --------------------------------------------------------------- 压缩请求超长时的缩比
#: 压缩请求被 provider 以"过长"拒绝后，按此序列缩小目标预算。0.85 起手是因为
#: 超长通常只超一点（工具输出占多数），直接砍半会白白丢掉信息；
#: 0.35 是下限：再小摘要模型拿不到足够信息，产出的 checkpoint 无法继续工作。
SHRINK_FACTORS: tuple[float, ...] = (0.85, 0.7, 0.5, 0.35)

#: 每级缩比对应的降级级别（见 :class:`TranscriptLevel`）。顺序必须与
#: :data:`SHRINK_FACTORS` 等长：索引 i 表示"第 i 次重试用哪个降级级别"。
SHRINK_LEVELS: tuple[int, ...] = (1, 2, 3, 4)

#: 模板不合规时最多提醒一次（重试一次即放弃，避免与模型反复拉锯）。
TEMPLATE_RETRY_LIMIT = 1

#: 模板不合规时的提醒文案（逐字使用）。
TEMPLATE_RETRY_REMINDER = "未按模板返回，不要调用工具，用模板标题以纯文本重写"

# --------------------------------------------------------------------------- 转写预算
#: 转写时单条工具输出的保留字符数（第 0/1 级）。与 ``server.runner`` 的展示截断
#: 同量级（2000），使"模型看到的"与"用户看到的"在细节程度上保持一致。
TRANSCRIPT_TOOL_OUTPUT_CHARS = 2_000

#: 转写时单条工具入参的保留字符数（第 2 级：去掉工具输出后仍保留参数轮廓）。
TRANSCRIPT_TOOL_ARGS_CHARS = 400

#: 转写时单条模型正文的保留字符数（第 3 级起：只保留开头，用于定位话题）。
TRANSCRIPT_ASSISTANT_TEXT_CHARS = 600

#: 被整段省略时的占位行（逐字使用，``N`` 为被省略的旧轮次数量）。
OMITTED_EXCHANGES_TEMPLATE = "[{count} older exchanges omitted]"

# --------------------------------------------------------------------------- 标记
#: checkpoint 消息在 ``additional_kwargs`` 下的标记键。用于：
#: ① 请求视图识别"从这里开始"；② 历史接口跳过该条不展示；③ 排查时能直接看出来。
CHECKPOINT_MARKER_KEY = "fiagent_compaction"

#: 标记结构版本。新增字段时递增，读取方按版本兼容（旧版本缺字段一律按默认值处理）。
CHECKPOINT_MARKER_VERSION = 1


class TranscriptLevel(IntEnum):
    """压缩请求的保真级别（数值越大信息越少）。

    级别顺序即降级阶梯，与规格一致：

    * ``FULL``：原始消息结构（不降级）；
    * ``TRUNCATE_TOOL_OUTPUT``：仍保留结构，只截断工具输出；
    * ``DROP_TOOL_OUTPUT``：去掉工具输出，截断工具入参；
    * ``USER_TEXT_ONLY``：只留用户文本；
    * ``OMIT_OLDER``：整段省略旧轮次，只留最新一轮。

    ``FULL`` 不是"转写级别"，它表示"直接发原始消息"，由调用方分支处理。
    """

    FULL = 0
    TRUNCATE_TOOL_OUTPUT = 1
    DROP_TOOL_OUTPUT = 2
    USER_TEXT_ONLY = 3
    OMIT_OLDER = 4


#: 保留原文注入 ``<recent-context>`` 时使用的级别（规格：长工具输出截断）。
RECENT_CONTEXT_LEVEL = TranscriptLevel.TRUNCATE_TOOL_OUTPUT
