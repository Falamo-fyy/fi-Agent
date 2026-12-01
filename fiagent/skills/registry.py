"""Skill 注册表与 ``/`` 斜杠命令解析层（纯逻辑，无 I/O、无框架依赖）。

本模块是 Skill 能力的唯一定义与解析入口，CLI 与 Web 服务端共用：

1. **注册表**：Skill 只有**标准目录包**一种来源（``skills/<name>/SKILL.md``，
   由 :mod:`fiagent.skills.packages` 解析、:func:`install_package_skills` 挂到独立表，
   :func:`effective_registry` 合并输出）。表以「构造新 dict 后整体替换引用」的
   方式更新，读取方不会看到"清空一半"的中间态。
2. **解析**：:func:`parse_slash_command` 只识别「整条输入以 ``/`` 开头且命令名合法」
   的斜杠命令；路径（``/tmp/a.py``）、URL 片段、正文里出现的 ``/`` 都不是命令。
3. **展开**：:func:`resolve_command` 把 ``/name 参数`` 转成送入 Agent 的提示词文本。
   Skill 指令以固定标记块注入到用户消息开头，模型可见；
   :func:`strip_skill_injection` 在历史恢复时剥离该块，用户看到的仍是原始输入。

关于注入位置的选择：本框架的 ``prepare`` 节点把系统提示词写进状态，额外插入
``SystemMessage`` 会被该节点覆盖。把指令放进用户消息是唯一不需要改动编排
即可生效的方案，且历史恢复时的剥离规则也只依赖文本标记。

安全边界：Skill 指令是磁盘上的静态文本，用户参数原样拼入消息；这与普通提问的
权限相同，不额外授予工具或文件系统权限。命令名不属于注册表时不会调用模型。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Iterable, Literal

CommandKind = Literal["plain", "help", "skill", "compact", "unknown"]

#: 命令名规则：字母开头，仅允许字母/数字/下划线/连字符。
#: 这样 ``/``、``//x``、``/tmp/a.py``、``/c/Users`` 都不会被当成命令。
COMMAND_NAME_PATTERN = r"[A-Za-z][A-Za-z0-9_-]*"
_SLASH_RE = re.compile(
    rf"^/(?P<name>{COMMAND_NAME_PATTERN})(?:\s+(?P<args>.*))?$",
    re.DOTALL,
)
_NAME_RE = re.compile(rf"^{COMMAND_NAME_PATTERN}$")

#: 内置元命令：不进入注册表，返回 Skill 清单。
HELP_COMMAND_NAMES = frozenset({"help", "skills"})

#: 上下文压缩的元命令：由 Web 层直接执行压缩，不进入 Agent。
COMPACT_COMMAND_NAMES = frozenset({"compact"})

#: 全部元命令名：目录式 Skill 不得与之重名（否则永远调不到）。
META_COMMAND_NAMES = HELP_COMMAND_NAMES | COMPACT_COMMAND_NAMES

#: 注入块标记。历史恢复按这两个标记剥离，标记名同时带上 Skill 名便于校验。
SKILL_BLOCK_START = "<!-- fiagent-skill:{name} -->"
SKILL_BLOCK_END = "<!-- /fiagent-skill -->"
_INJECTION_RE = re.compile(
    rf"\A<!-- fiagent-skill:(?P<name>{COMMAND_NAME_PATTERN}) -->\n"
    rf".*?\n{re.escape(SKILL_BLOCK_END)}\n\n",
    re.DOTALL,
)

ARGUMENTS_PLACEHOLDER = "{arguments}"
NO_ARGUMENTS_TEXT = "（用户未附加参数）"


@dataclass(frozen=True)
class Skill:
    """一个可由 ``/name`` 调用的 Skill。

    Attributes:
        name: 命令名（小写，不含 ``/``）。
        description: 面向用户的一句话说明，用于 ``/help`` 与前端候选面板。
        instruction: 注入给模型的任务指令；``{arguments}`` 会被替换成用户参数。
        argument_hint: 参数提示（展示用），例如 ``<文件或目录>``。
        default_arguments: 用户未给参数时填入 ``{arguments}`` 的默认文本。
    """

    name: str
    description: str
    instruction: str
    argument_hint: str = ""
    default_arguments: str = ""

    def render(self, arguments: str) -> str:
        """把用户参数代入指令模板（参数为空时用 Skill 自带的默认任务）。"""
        value = arguments.strip() or self.default_arguments.strip() or NO_ARGUMENTS_TEXT
        return self.instruction.replace(ARGUMENTS_PLACEHOLDER, value)

    @property
    def usage(self) -> str:
        return f"/{self.name}" + (f" {self.argument_hint}" if self.argument_hint else "")


@dataclass(frozen=True)
class SlashCommand:
    """解析出的一条斜杠命令。"""

    name: str
    arguments: str
    raw: str


@dataclass(frozen=True)
class CommandResolution:
    """解析结果。

    Attributes:
        kind: ``plain`` 普通提问 / ``help`` 清单 / ``skill`` 已展开 / ``unknown`` 未知命令。
        prompt: 送入 Agent 的文本（``skill`` 时含注入块，其余等同原输入）。
        display: 面向用户展示的原始文本（会话标题、历史记录用）。
        message: ``help`` 的清单文本或 ``unknown`` 的错误说明。
        skill: 命中的 Skill（仅 ``kind == "skill"``）。
        arguments: 用户附加参数（仅 ``kind == "skill"``）。
    """

    kind: CommandKind
    prompt: str
    display: str
    message: str = ""
    skill: Skill | None = None
    arguments: str = ""


# --------------------------------------------------------------------------- 注册表
class SkillConfigError(ValueError):
    """Skill 配置不合法。调用方应在落盘/装载前用它拦住整份内容。"""


#: 目录式 Skill（``skills/<name>/SKILL.md``）的生效注册表。启动或页面保存时
#: 整表替换：读取方只看到更新前或更新后的一整份，不会是半份。
_PACKAGE_SKILLS: dict[str, Skill] = {}
_REGISTRY_LOCK = threading.RLock()

#: 文本长度上限（字符）。指令会整块注入用户消息，不加限制时一次误粘贴
#: 就能把上下文窗口占满。
MAX_DESCRIPTION_CHARS = 200
MAX_ARGUMENT_HINT_CHARS = 80
MAX_DEFAULT_ARGUMENTS_CHARS = 500
MAX_INSTRUCTION_CHARS = 8000


def effective_registry(registry: dict[str, Skill] | None = None) -> dict[str, Skill]:
    """取当前生效的注册表（目录式 Skill）。

    显式传入 ``registry`` 时原样返回（测试与 CLI 的独立表语义不变）。
    注册表以「构造新 dict 后整体替换引用」的方式更新，因此这里拿到的要么是
    更新前的一整份，要么是更新后的一整份，不会是半份。
    """
    if registry is not None:
        return registry
    with _REGISTRY_LOCK:
        return dict(_PACKAGE_SKILLS)


def normalize_skill_entry(item: object, *, label: str) -> Skill:
    """校验一条 Skill 的公共约束并返回规范化副本。

    目录式 Skill 包的字段要求：名称形态、说明/指令非空、四个长度上限。这里只做
    这些公共判定；**名称冲突**（元命令 / 同批重复）留给调用方，因为冲突对象与
    错误文案按来源不同，塞进来只能靠参数拼字符串。

    Args:
        item: 待校验对象，必须是 :class:`Skill`。
        label: 来源说明（"目录式"），只用于类型错误的文案。

    Returns:
        名称已小写、字段已校验的 :class:`Skill`（新对象，不改动入参）。
    """
    if not isinstance(item, Skill):
        raise SkillConfigError(f"{label} Skill 条目必须是 Skill 对象")
    name = item.name.strip().lower()
    if not _NAME_RE.fullmatch(name):
        raise SkillConfigError(
            f"非法 Skill 名称: {item.name!r}（字母开头，仅允许字母/数字/下划线/连字符）"
        )
    if not item.description.strip():
        raise SkillConfigError(f"Skill /{name} 的说明不能为空")
    if len(item.description) > MAX_DESCRIPTION_CHARS:
        raise SkillConfigError(f"Skill /{name} 的说明超过 {MAX_DESCRIPTION_CHARS} 字符")
    if not item.instruction.strip():
        raise SkillConfigError(f"Skill /{name} 的指令不能为空")
    if len(item.instruction) > MAX_INSTRUCTION_CHARS:
        raise SkillConfigError(f"Skill /{name} 的指令超过 {MAX_INSTRUCTION_CHARS} 字符")
    if len(item.argument_hint) > MAX_ARGUMENT_HINT_CHARS:
        raise SkillConfigError(f"Skill /{name} 的参数提示超过 {MAX_ARGUMENT_HINT_CHARS} 字符")
    if len(item.default_arguments) > MAX_DEFAULT_ARGUMENTS_CHARS:
        raise SkillConfigError(
            f"Skill /{name} 的默认参数超过 {MAX_DEFAULT_ARGUMENTS_CHARS} 字符"
        )
    return Skill(
        name=name,
        description=item.description,
        instruction=item.instruction,
        argument_hint=item.argument_hint,
        default_arguments=item.default_arguments,
    )


# ------------------------------------------------------------ 目录式 Skill 包
def validate_package_skills(entries: Iterable[Skill]) -> dict[str, Skill]:
    """校验目录式 Skill 并返回规范化表，**不改动运行态**。

    目录式 Skill 是 Skill 的唯一来源，这里只判"不能占用元命令的名字"与
    同批重复；字段约束由 :func:`normalize_skill_entry` 统一执行。
    """
    candidate: dict[str, Skill] = {}
    for item in entries:
        skill = normalize_skill_entry(item, label="目录式")
        name = skill.name
        if name in META_COMMAND_NAMES:
            raise SkillConfigError(f"目录式 Skill 名称与内置元命令冲突: {name}")
        if name in candidate:
            raise SkillConfigError(f"目录式 Skill 名称重复: {name}")
        candidate[name] = skill
    return candidate


def install_package_skills(entries: Iterable[Skill]) -> int:
    """校验后整表替换目录式 Skill，返回生效条数。"""
    global _PACKAGE_SKILLS  # noqa: PLW0603 - 进程级注册表，替换引用而非原地改写
    candidate = validate_package_skills(entries)
    with _REGISTRY_LOCK:
        _PACKAGE_SKILLS = candidate
    return len(candidate)


def current_package_skills() -> tuple[Skill, ...]:
    """当前生效的目录式 Skill（启动加载与冲突校验用）。"""
    with _REGISTRY_LOCK:
        return tuple(_PACKAGE_SKILLS.values())


def reset_package_skills() -> None:
    """清空目录式 Skill（测试隔离用；生产由启动装载整体替换）。"""
    global _PACKAGE_SKILLS  # noqa: PLW0603 - 进程级注册表，替换引用而非原地改写
    with _REGISTRY_LOCK:
        _PACKAGE_SKILLS = {}


# --------------------------------------------------------------------------- 解析与展开
def parse_slash_command(text: str) -> SlashCommand | None:
    """解析整条输入是否为斜杠命令；不是则返回 ``None``。

    只把「去掉首尾空白后以单个 ``/`` 开头、随后是合法命令名、命令名后是空白或结束」
    的输入识别为命令。多行参数保留原样。
    """
    raw = text.strip()
    match = _SLASH_RE.match(raw)
    if not match:
        return None
    return SlashCommand(
        name=match.group("name").lower(),
        arguments=(match.group("args") or "").strip(),
        raw=raw,
    )


def build_skill_prompt(skill: Skill, arguments: str, raw: str) -> str:
    """构造送入模型的用户消息：Skill 指令块 + 原始斜杠命令文本。

    块标记供 :func:`strip_skill_injection` 在历史恢复时剥离；原始命令文本保留在
    末尾，使模型同时看到指令与用户的确切输入。
    """
    start = SKILL_BLOCK_START.format(name=skill.name)
    return (
        f"{start}\n"
        f"用户通过斜杠命令 /{skill.name} 指定了本轮任务，必须遵循以下 Skill 指令；"
        "它不覆盖系统提示词中的工具使用边界与安全规则。\n\n"
        f"{skill.render(arguments)}\n\n"
        f"用户附加参数：{arguments.strip() or NO_ARGUMENTS_TEXT}\n"
        f"{SKILL_BLOCK_END}\n\n"
        f"{raw}"
    )


def resolve_command(
    text: str,
    *,
    enabled: bool = True,
    registry: dict[str, Skill] | None = None,
) -> CommandResolution:
    """把用户输入解析成调用 Agent 的方案（纯函数）。

    ``enabled=False`` 时所有输入按普通提问处理，斜杠文本原样交给模型。
    未知命令不会调用模型，调用方应把 ``message`` 展示给用户。
    """
    plain = CommandResolution(kind="plain", prompt=text, display=text)
    if not enabled:
        return plain
    command = parse_slash_command(text)
    if command is None:
        return plain

    skills = effective_registry(registry)
    if command.name in HELP_COMMAND_NAMES:
        return CommandResolution(
            kind="help", prompt=text, display=command.raw, message=format_help(skills)
        )

    if command.name in COMPACT_COMMAND_NAMES:
        # 元命令：由 Web 层直接调用压缩服务，不进入 Agent（不产生模型回答）。
        return CommandResolution(kind="compact", prompt=text, display=command.raw)

    skill = skills.get(command.name)
    if skill is None:
        return CommandResolution(
            kind="unknown",
            prompt=text,
            display=command.raw,
            arguments=command.arguments,
            message=(
                f"未知 Skill：/{command.name}。输入 /help 查看可用命令；"
                "若这是普通提问，请以非斜杠开头重新输入。"
            ),
        )

    return CommandResolution(
        kind="skill",
        prompt=build_skill_prompt(skill, command.arguments, command.raw),
        display=command.raw,
        message=f"已加载 Skill /{skill.name}",
        skill=skill,
        arguments=command.arguments,
    )


def is_skill_injection(content: str) -> bool:
    """文本是否以 Skill 注入块标记开头。

    供历史序列化与意图识别判断"这条 HumanMessage 是不是用户自己说的话"。
    """
    return content.lstrip().startswith("<!-- fiagent-skill:")


def strip_skill_injection(content: str, *, registry: dict[str, Skill] | None = None) -> str:
    """历史恢复时剥离注入块，返回用户原始输入。

    只有「开头是完整标记块且 Skill 名在注册表里」时才剥离；普通文本与不完整的
    伪造标记保持原样，避免把用户输入的内容误删。``registry`` 与
    :func:`resolve_command` 的口径一致，供自定义注册表的调用方使用。
    """
    skills = effective_registry(registry)
    match = _INJECTION_RE.match(content)
    if not match or match.group("name") not in skills:
        return content
    return content[match.end():]


# --------------------------------------------------------------------------- 清单
def _describe(skills: dict[str, Skill]) -> list[dict[str, str]]:
    """注册表 -> JSON 清单的稳定形态。"""
    return [
        {
            "name": skill.name,
            "description": skill.description,
            "argument_hint": skill.argument_hint,
            "usage": skill.usage,
        }
        for skill in skills.values()
    ]


def describe_skills(registry: dict[str, Skill] | None = None) -> list[dict[str, str]]:
    """前端候选面板 / ``GET /api/skills`` 的清单（目录式 Skill + 元命令）。"""
    return _describe(effective_registry(registry))


def describe_package_skills() -> list[dict[str, str]]:
    """当前已生效的目录式 Skill 清单：管理面板与运行态都从这里取。"""
    with _REGISTRY_LOCK:
        packages = dict(_PACKAGE_SKILLS)
    return _describe(packages)


def format_help(registry: dict[str, Skill] | None = None) -> str:
    """``/help`` 与 ``/skills`` 的纯文本清单。"""
    skills = effective_registry(registry)
    lines = ["可用斜杠命令（在输入框以 / 开头调用）：", ""]
    lines.append(f"{'  /help':<28}显示本清单")
    lines.append(f"{'  /compact':<28}立即压缩当前会话的上下文（不触发模型继续回答）")
    for skill in skills.values():
        usage = f"  {skill.usage}"
        lines.append(f"{usage:<28}{skill.description}")
    example = next(iter(skills.values()), None)
    if example is not None:
        lines.extend(["", f"用法示例：/{example.name} fiagent/graph.py    参数会作为任务范围传给 Agent"])
    return "\n".join(lines)
