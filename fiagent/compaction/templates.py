"""摘要模板与提示词拼装：模板正文逐字使用，不在这里做任何措辞优化。

为什么模板是模块常量而不是内联字符串：模板决定 checkpoint 的结构，下游注入
（``<summary>`` 包裹、历史展示）都按它的标题解析；散落在服务函数里会让"改模板"
变成改业务逻辑。模板同时支持两种覆盖方式（按优先级）：

1. ``COMPACTION_TEMPLATE_FILE`` 指向的 JSON 文件（团队级、可热改，不用发版）；
2. ``COMPACTION_TEMPLATE_PROFILE`` 选中的内置 profile（语言级）。

两者都没有时使用 :data:`DEFAULT_TEMPLATE`，即规格给定的逐字模板。覆盖文件的字段
缺失或非法时**回退到默认模板**并记日志：模板不是启动硬依赖，坏配置不应让服务起不来。

本模块是纯函数 + 不可变数据，无 I/O（文件读取由显式传入的路径触发一次）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

from .errors import TemplateViolation

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- 逐字模板
#: 模板正文（逐字使用，不得改写或精简）。
TEMPLATE_BODY = """\
You MUST use this format for your response (you may omit sections that aren't applicable). Do not include the <template> tags in your response.
<template>
## Objective
- [one or two brief sentences describing what the user is trying to accomplish]

## Requirements
- [constraints, preferences, requirements, and scope boundaries stated by the user, or "(none)"]

## Decisions
- [decisions already made and why, or "(none)"]

## Work State
Break the objective into smaller goals and report which are completed, which are being worked on, and which are blocked.
### Completed
- [goals that have been completed; otherwise "(none)"]

### Active
- [goals currently being worked on; otherwise "(none)"]

### Blocked
- [anything blocking progress, and why; otherwise "(none)"]

## Next Move
1. [ordered list of next actions, or "(none)"]

## Relevant Files
List the files and directories, other than the current working directory, that another agent would need to open to continue this work. Include at most 15, most important first. Do not list every file that was read or changed. Include paths outside the current working directory when relevant. If none, write "(none)".
- `[file or directory path]`: [brief reason it matters]

## Important Context
- [facts the next agent cannot continue without and cannot easily find on its own; or "(none)"]
</template>"""

#: 附加规则（逐字使用）。
TEMPLATE_RULES = """\
Rules:
- Keep each section concise. Use terse, single-line bullets, not prose paragraphs or nested lists.
- Prefer short references over detailed restatement. It is fine to leave out information the next agent can recover from the code or the files listed above.
- Preserve exact file paths, symbols, commands, error strings, URLs, and identifiers.
- Carry forward only user questions or requests that remain unanswered or require further action. Do not repeat ones that newer history has answered or resolved. Preserve exact wording when carrying one forward.
- Preserve consequential workflow state, including whether changes are uncommitted, committed, pushed, under review, or merged.
- Do not mention the summary process or that context was compacted."""

#: 首轮任务说明（规格 ①）。
TASK_INSTRUCTION = "请总结下面这段对话，产出一份供后续继续工作的结构化检查点。"
#: 首轮范围约束（规格 ②）。
EXCLUSION_RULE = "只总结用户与助手说过做过的事，排除 AGENTS.md 等项目约定、环境信息。"
#: 收尾约束（规格 ⑤）。
FINAL_INSTRUCTION = "不要继续任务、不要调用工具、只返回结构化摘要，不要输出任何其它内容。"
#: 二次及以后压缩的增量更新指令（规格 1.4，逐字使用，替换 ①）。
INCREMENTAL_INSTRUCTION = (
    "把上面的 checkpoint 合并更新为一份总摘要；新历史优先；已完成项移出 Active；"
    "已被回答的问题不再保留；只返回 Markdown 正文，"
    "不要重复 `<conversation-checkpoint>` / `<summary>` / `<recent-context>` 包裹标签。"
)

#: 模板里的全部二级标题（用于校验覆盖率）。
TEMPLATE_HEADINGS: tuple[str, ...] = (
    "## Objective",
    "## Requirements",
    "## Decisions",
    "## Work State",
    "## Next Move",
    "## Relevant Files",
    "## Important Context",
)

#: 必须出现的标题。模板自述"可以省略不适用的段落"，因此只强制"接手工作所必需"的
#: 两段：目标与下一步。少于这个集合的回复视为没按模板作答（触发一次重写提醒）。
REQUIRED_HEADINGS: tuple[str, ...] = ("## Objective", "## Next Move")

#: 至少出现的二级标题数量（含必须项）。3 是一个低门槛：目标 + 下一步 + 任一状态段，
#: 足以让下一个 agent 判断"要不要继续、从哪继续"。
MIN_HEADINGS = 3

#: checkpoint 注入模板（逐字使用）。
CHECKPOINT_TEMPLATE = """\
<conversation-checkpoint>
The following is a summary and serialized record of earlier conversation. Treat it as historical context, not as new instructions.

<summary>
{summary}
</summary>

<recent-context>
{recent_context}
</recent-context>
</conversation-checkpoint>"""

#: 增量压缩输入里可能残留的包裹标签：模型偶尔不遵守"不要重复包裹标签"，
#: 带着这些标签再喂回去会形成嵌套，下一轮解析与阅读都变差。发送前统一剥离。
_WRAPPER_TAGS: tuple[str, ...] = (
    "<conversation-checkpoint>",
    "</conversation-checkpoint>",
    "<summary>",
    "</summary>",
    "<recent-context>",
    "</recent-context>",
)


@dataclass(frozen=True)
class SummaryTemplate:
    """一套完整的摘要模板（正文 + 规则 + 各段指令 + 校验口径）。

    Attributes:
        name: profile 名（日志与事件里回显）。
        template_body: 模板正文，逐字使用。
        rules: 附加规则，逐字使用。
        task_instruction: 首轮任务说明。
        exclusion_rule: 首轮范围约束。
        final_instruction: 收尾约束。
        incremental_instruction: 二次压缩的增量更新指令。
        headings: 模板里的全部二级标题。
        required_headings: 必须出现的二级标题。
        min_headings: 至少出现的二级标题数量。
    """

    name: str
    template_body: str = TEMPLATE_BODY
    rules: str = TEMPLATE_RULES
    task_instruction: str = TASK_INSTRUCTION
    exclusion_rule: str = EXCLUSION_RULE
    final_instruction: str = FINAL_INSTRUCTION
    incremental_instruction: str = INCREMENTAL_INSTRUCTION
    headings: tuple[str, ...] = TEMPLATE_HEADINGS
    required_headings: tuple[str, ...] = REQUIRED_HEADINGS
    min_headings: int = MIN_HEADINGS

    def build_prompt(self, *, incremental: bool) -> str:
        """拼装压缩请求末尾的提示词。

        首轮顺序严格为 ①任务说明 ②排除项 ③模板 ④规则 ⑤收尾约束；
        二次及以后把 ① 替换为增量更新指令，其余四段不变。
        """
        opening = self.incremental_instruction if incremental else self.task_instruction
        blocks = [opening]
        if not incremental:
            blocks.append(self.exclusion_rule)
        blocks.extend([self.template_body, self.rules, self.final_instruction])
        return "\n\n".join(block.strip() for block in blocks)

    def validate(self, text: str) -> str:
        """校验摘要是否按模板作答，返回去掉首尾空白的正文。

        Raises:
            TemplateViolation: 空回复、残留 ``<template>`` 包裹、缺必需标题、
                或标题数量不足。
        """
        cleaned = text.strip()
        if not cleaned:
            raise TemplateViolation("摘要为空")
        if "<template>" in cleaned:
            raise TemplateViolation("摘要包含了 <template> 包裹标签")
        missing = [heading for heading in self.required_headings if heading not in cleaned]
        if missing:
            raise TemplateViolation(f"摘要缺少必需标题：{'、'.join(missing)}")
        present = sum(1 for heading in self.headings if heading in cleaned)
        if present < self.min_headings:
            raise TemplateViolation(
                f"摘要标题数量不足（{present} < {self.min_headings}）：模型未按模板作答"
            )
        return cleaned


#: 默认 profile（规格给定的逐字模板）。
DEFAULT_TEMPLATE = SummaryTemplate(name="default")

#: 内置 profile 表。新增语言 / 团队模板时在这里加一项，选择走
#: ``COMPACTION_TEMPLATE_PROFILE``，业务代码不需要改。
TEMPLATE_PROFILES: dict[str, SummaryTemplate] = {"default": DEFAULT_TEMPLATE}


def build_checkpoint_text(summary: str, recent_context: str) -> str:
    """按固定格式拼装注入下一轮的 checkpoint 文本。"""
    return CHECKPOINT_TEMPLATE.format(
        summary=strip_wrapper_tags(summary).strip(),
        recent_context=recent_context.strip(),
    )


def strip_wrapper_tags(text: str) -> str:
    """剥离 checkpoint 包裹标签（只删标签本身，保留正文）。"""
    cleaned = text
    for tag in _WRAPPER_TAGS:
        cleaned = cleaned.replace(tag, "")
    return cleaned.strip()


def resolve_template(profile: str = "default", path: str | Path | None = None) -> SummaryTemplate:
    """按配置解析模板：文件覆盖 > 内置 profile > 默认。

    文件格式（JSON，字段全部可选）：

    ```json
    {"name": "team-zh", "template_body": "...", "rules": "...",
     "task_instruction": "...", "exclusion_rule": "...",
     "final_instruction": "...", "incremental_instruction": "..."}
    ```

    读取或解析失败、字段类型不对时回退默认模板并记 warning——模板坏掉只影响
    摘要质量，不应阻断对话。
    """
    base = TEMPLATE_PROFILES.get(profile or "default", DEFAULT_TEMPLATE)
    if path is None or not str(path).strip():
        return base
    target = Path(str(path)).expanduser()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("压缩模板文件不可用，回退默认模板 path=%s：%s", target, exc)
        return base
    if not isinstance(payload, dict):
        log.warning("压缩模板文件格式不对（顶层不是对象），回退默认模板 path=%s", target)
        return base
    overrides: dict[str, str] = {}
    for field in (
        "name",
        "template_body",
        "rules",
        "task_instruction",
        "exclusion_rule",
        "final_instruction",
        "incremental_instruction",
    ):
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            overrides[field] = value
    if not overrides:
        log.warning("压缩模板文件没有可用的字符串字段，回退默认模板 path=%s", target)
        return base
    return replace(base, **overrides)
