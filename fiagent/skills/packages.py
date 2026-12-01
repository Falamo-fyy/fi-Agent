"""目录式 Skill 包：``skills/<name>/SKILL.md`` + ``references/`` 参考资料。

这是 Skill 的**唯一来源**，也是标准 Agent Skill 的组织形态——按渐进式披露
分层，而不是把全部内容塞进一条内联指令：

1. ``SKILL.md`` 的正文是**核心流程**，启动时解析并注入给模型；
2. ``references/`` 下的详细资料不注入，由 ``skill_read`` 工具在需要时按文件读取；
3. 包目录本身不进入用户工作区，因此不受 ``file_view`` 的工作区隔离限制。

解析失败按 fail closed 处理：SKILL.md 格式错误、超过 200 行、指令超长或名称与
目录不一致都会抛出 :class:`SkillConfigError`，让启动阶段直接暴露问题，而不是
带着半份配置运行。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..paths import is_within, resolve_path
from .registry import (
    COMMAND_NAME_PATTERN,
    MAX_INSTRUCTION_CHARS,
    Skill,
    SkillConfigError,
    install_package_skills,
    normalize_skill_entry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGES_ROOT = "skills"
SKILL_FILE = "SKILL.md"
REFERENCES_DIR = "references"
MAX_SKILL_LINES = 200

#: 目录名与 frontmatter 的 name 都遵守斜杠命令的命名规则。
_NAME_RE = re.compile(rf"^{COMMAND_NAME_PATTERN}$")

#: SKILL.md 支持的 frontmatter 字段；未知字段忽略，方便以后扩展。
_FRONTMATTER_FIELDS = frozenset({"name", "description", "argument_hint", "default_arguments"})


@dataclass(frozen=True)
class SkillPackage:
    """一个已解析的目录式 Skill。"""

    skill: Skill
    root: Path


def resolve_packages_root(raw: str) -> Path:
    """把配置里的根目录解析成绝对路径；相对路径以仓库根目录为基准。"""
    value = (raw or "").strip() or DEFAULT_PACKAGES_ROOT
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return Path(os.path.normpath(path))


def parse_skill_text(text: str, *, source: str = "SKILL.md") -> tuple[dict[str, str], str]:
    """解析 ``---`` 包围的 frontmatter 与正文。

    frontmatter 只支持 ``key: value`` 这一层子集，不引入 YAML 依赖；值两侧的
    成对引号会去掉。正文去掉首尾空白，行数超过 :data:`MAX_SKILL_LINES` 时拒绝。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillConfigError(f"{source} 必须以 --- 开头的 frontmatter 开始")
    try:
        end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
    except StopIteration as exc:
        raise SkillConfigError(f"{source} 的 frontmatter 缺少结束标记 ---") from exc

    meta: dict[str, str] = {}
    for raw in lines[1:end]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = raw.partition(":")
        if not separator:
            raise SkillConfigError(f"{source} 的 frontmatter 行无法解析：{raw!r}")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key in _FRONTMATTER_FIELDS:
            meta[key] = value

    for required in ("name", "description"):
        if not meta.get(required):
            raise SkillConfigError(f"{source} 的 frontmatter 缺少 {required}")

    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise SkillConfigError(f"{source} 的正文为空")
    body_lines = len(body.splitlines())
    if body_lines > MAX_SKILL_LINES:
        raise SkillConfigError(
            f"{source} 正文 {body_lines} 行，超过 {MAX_SKILL_LINES} 行上限；"
            "请把详细内容移到 references/ 并保持 SKILL.md 精简"
        )
    if len(body) > MAX_INSTRUCTION_CHARS:
        raise SkillConfigError(
            f"{source} 正文 {len(body)} 字符，超过注入上限 {MAX_INSTRUCTION_CHARS}；"
            "请精简 SKILL.md 或拆分到 references/"
        )
    return meta, body


def load_skill_packages(root: Path) -> list[SkillPackage]:
    """扫描根目录下的 Skill 包（每个子目录一个 SKILL.md）。

    没有 SKILL.md 的子目录会被跳过（例如 ``references`` 之外的辅助目录），
    这样根目录可以同时放其它内容。目录名必须与 frontmatter 的 name 一致：
    否则 ``skill_read`` 按 name 定位不到文件，错误会延迟到运行时才暴露。

    字段约束（名称形态、非空、长度上限）统一交给
    :func:`fiagent.skills.registry.normalize_skill_entry`；这里只负责解析文件与"名称 = 目录名"。
    """
    if not root.exists():
        return []
    if not root.is_dir():
        raise SkillConfigError(f"Skill 包根目录不是目录：{root}")

    packages: list[SkillPackage] = []
    seen: set[str] = set()
    for child in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        skill_file = child / SKILL_FILE
        if not skill_file.is_file():
            continue
        meta, body = parse_skill_text(
            skill_file.read_text(encoding="utf-8"), source=str(skill_file)
        )
        skill = normalize_skill_entry(
            Skill(
                name=meta["name"],
                description=meta["description"],
                instruction=body,
                argument_hint=meta.get("argument_hint", ""),
                default_arguments=meta.get("default_arguments", ""),
            ),
            label="目录式",
        )
        if skill.name != child.name:
            raise SkillConfigError(
                f"{skill_file} 的 name={skill.name!r} 与目录名 {child.name!r} 不一致"
            )
        if skill.name in seen:
            raise SkillConfigError(f"Skill 包名称重复：{skill.name}")
        seen.add(skill.name)
        packages.append(SkillPackage(skill=skill, root=child))
    return packages


def install_skills_from_root(root: Path) -> int:
    """扫描根目录并整表替换运行时注册表，返回生效条数。

    启动（CLI / Web）与页面保存共用这一个入口，"解析失败即失败"和
    "没有包就是空注册表"两种口径只在这里维护一次。
    """
    packages = load_skill_packages(root)
    return install_package_skills([item.skill for item in packages])


def resolve_package_dir(root: Path, name: str) -> Path | None:
    """按名称定位包目录；只判断目录与 ``SKILL.md`` 是否存在，不解析内容。

    删除坏包时不能因为自己的 ``SKILL.md`` 解析失败而无法删除，因此这里与
    :func:`find_skill_package` 分开：名称非法仍然拒绝。
    """
    normalized = validate_package_name(name)
    target = root / normalized
    return target if (target / SKILL_FILE).is_file() else None


def validate_package_name(name: str) -> str:
    """校验并返回小写包名；任何路径片段（``/``、``..``）都不在允许字符集内。"""
    normalized = name.strip().lower()
    if not _NAME_RE.fullmatch(normalized):
        raise SkillConfigError(
            f"非法 Skill 名称：{name!r}（字母开头，仅允许字母/数字/下划线/连字符）"
        )
    return normalized


def find_skill_package(root: Path, name: str) -> SkillPackage | None:
    """按名称定位并解析一个 Skill 包；只读目标文件，不受其它坏包影响。"""
    normalized = validate_package_name(name)
    target = root / normalized
    skill_file = target / SKILL_FILE
    if not skill_file.is_file():
        return None
    meta, body = parse_skill_text(skill_file.read_text(encoding="utf-8"), source=str(skill_file))
    skill = normalize_skill_entry(
        Skill(
            name=meta["name"],
            description=meta["description"],
            instruction=body,
            argument_hint=meta.get("argument_hint", ""),
            default_arguments=meta.get("default_arguments", ""),
        ),
        label="目录式",
    )
    if skill.name != normalized:
        raise SkillConfigError(f"{skill_file} 的 name={skill.name!r} 与目录名 {normalized!r} 不一致")
    return SkillPackage(skill=skill, root=target)


def list_references(package_root: Path) -> list[str]:
    """列出 ``references/`` 下的 Markdown 文件名（仅展示用，不读取内容）。"""
    base = package_root / REFERENCES_DIR
    if not base.is_dir():
        return []
    return sorted(item.name for item in base.glob("*.md") if item.is_file())


def describe_package(package: SkillPackage, *, include_instruction: bool = False) -> dict[str, Any]:
    """把 Skill 包转成管理面板使用的 JSON 形态。

    ``path`` 是包目录（面板上展示给运维定位），``skill_file`` 是 ``SKILL.md`` 的
    绝对路径。``include_instruction`` 用于编辑时回填正文——列表接口不带正文，
    避免一次把几十份指令全文塞进抽屉。
    """
    skill = package.skill
    data: dict[str, Any] = {
        "name": skill.name,
        "description": skill.description,
        "argument_hint": skill.argument_hint,
        "default_arguments": skill.default_arguments,
        "usage": skill.usage,
        "path": str(package.root),
        "skill_file": str(package.root / SKILL_FILE),
        "references": list_references(package.root),
    }
    if include_instruction:
        data["instruction"] = skill.instruction
    return data


def render_skill_text(skill: Skill) -> str:
    """按标准 Agent Skill 目录包格式生成 ``SKILL.md`` 文本。

    frontmatter 只写解析器支持的字段，正文就是注入给模型的指令。meta 值里出现
    换行会破坏 ``key: value`` 结构，因此提前拒绝，而不是写出一个下次启动才
    报错的坏文件。
    """
    meta = {
        "name": skill.name,
        "description": skill.description,
        "argument_hint": skill.argument_hint,
        "default_arguments": skill.default_arguments,
    }
    lines = ["---"]
    for key, value in meta.items():
        if "\n" in value or "\r" in value:
            raise SkillConfigError(f"Skill {key} 不能包含换行")
        if key in {"name", "description"} or value.strip():
            lines.append(f"{key}: {value.strip()}")
    lines.extend(["---", "", skill.instruction.strip(), ""])
    return "\n".join(lines)


def write_skill_package(root: Path, skill: Skill, *, create: bool) -> Path:
    """新建或更新一个 Skill 包，返回包目录。

    调用方负责名称冲突与运行态热应用；这里只做「目录是否存在」与「写盘前
    能重新解析」两件事。先渲染并回解析再落盘，保证页面上填的内容不会生成
    一份重启时才暴露问题的 ``SKILL.md``。
    """
    target = root / skill.name
    if create:
        if target.exists():
            raise SkillConfigError(f"Skill 已存在：/{skill.name}")
    elif not (target / SKILL_FILE).is_file():
        raise SkillConfigError(f"Skill 不存在：/{skill.name}")

    text = render_skill_text(skill)
    meta, body = parse_skill_text(text, source=str(target / SKILL_FILE))
    expected = {
        "name": skill.name,
        "description": skill.description.strip(),
        "argument_hint": skill.argument_hint.strip(),
        "default_arguments": skill.default_arguments.strip(),
    }
    actual = {key: meta.get(key, "") for key in expected}
    if actual != expected or body != skill.instruction.strip():
        raise SkillConfigError(
            f"Skill /{skill.name} 写入前回解析结果不一致；"
            "请检查说明/参数提示是否成对使用了引号或包含换行"
        )

    target.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(target / SKILL_FILE, text)
    return target


def _atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + ``os.replace``，保证读到的永远是完整文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - 清理失败不影响主流程
                pass


def read_reference(
    root: Path,
    name: str,
    path: str,
    *,
    max_chars: int,
    max_bytes: int,
) -> str:
    """读取 ``skills/<name>/references/`` 下的一个 Markdown 文件。

    只允许访问 references 目录内的文件：绝对路径、``..`` 片段与非 ``.md``
    后缀都会被拒绝。路径既接受 ``sql-reference.md`` 也接受
    ``references/sql-reference.md``，减少模型写错前缀的概率。
    """
    normalized = name.strip().lower()
    if not _NAME_RE.fullmatch(normalized):
        raise SkillConfigError(f"非法 Skill 名称：{name!r}")
    base = (root / normalized / REFERENCES_DIR).resolve()
    if not base.is_dir():
        raise SkillConfigError(f"Skill {normalized} 没有 references/ 目录")

    relative = path.strip().replace("\\", "/")
    while relative.startswith("./"):
        relative = relative[2:]
    prefix = f"{REFERENCES_DIR}/"
    if relative.startswith(prefix):
        relative = relative[len(prefix) :]
    if not relative:
        raise SkillConfigError("参考资料路径不能为空")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise SkillConfigError(f"参考资料路径越界：{path!r}")
    candidate = resolve_path(relative, base)
    if not is_within(candidate, [base]):
        raise SkillConfigError(f"参考资料路径越界：{path!r}")
    if candidate.suffix.lower() != ".md":
        raise SkillConfigError(f"参考资料只允许 .md 文件：{path!r}")
    if not candidate.is_file():
        available = ", ".join(sorted(item.name for item in base.glob("*.md"))) or "无"
        raise SkillConfigError(f"参考资料不存在：{path!r}（可用：{available}）")
    if candidate.stat().st_size > max_bytes:
        raise SkillConfigError(f"参考资料超过 {max_bytes} 字节：{path!r}")

    content = candidate.read_text(encoding="utf-8")
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars]
    body = f"[skill_read] {normalized}/{REFERENCES_DIR}/{relative_path.as_posix()}\n{content}"
    if truncated:
        body += f"\n\n（内容超过 {max_chars} 字符，已截断；请缩小范围或分段读取。）"
    return body
