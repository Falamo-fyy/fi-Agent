"""标准 Agent Skill 目录包的管理与热应用。

**谁能改**：本模块不做角色判断——单用户本地部署下，所有能访问本服务的调用方
都被视为本机用户。接口必须是**固定路径**：只接受
``/api/skill-admin/packages`` 与 ``/api/skill-admin/packages/{name}``，
``name`` 由 :func:`fiagent.skills.packages.validate_package_name` 的命名规则
约束（字母开头，仅字母/数字/下划线/连字符），不接受客户端拼任意路径。

**Skill 只有一种来源**：标准目录包 ``skills/<name>/SKILL.md`` + ``references/``。
页面的新建/编辑/删除与随仓库发布的包完全同形态：写 ``SKILL.md``、重扫整目录、
整表替换运行时注册表，随后 ``GET /api/skills`` 与斜杠解析立即生效。

**一致性顺序**：保存先写 ``SKILL.md``、再重扫并替换运行态，任一步失败都把
文件与注册表回滚到保存前的快照。反过来（先替换再写盘）在写盘失败时会留下
"磁盘是新配置、运行态是旧配置"的状态，而页面已经显示保存失败，排查成本很高。

**作用范围**：注册表是进程级的。多实例部署时，保存只热应用当前实例，
其余实例要重启或各自保存一次；部署级 ``SKILL_ENABLED=false`` 时配置保留但不生效。
"""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Any

from fiagent.config import Settings
from fiagent.skills.packages import (
    describe_package,
    find_skill_package,
    install_skills_from_root,
    load_skill_packages,
    resolve_package_dir,
    resolve_packages_root,
    write_skill_package,
)
from fiagent.skills.registry import (
    META_COMMAND_NAMES,
    Skill,
    SkillConfigError,
    current_package_skills,
    describe_package_skills,
    describe_skills,
    install_package_skills,
    normalize_skill_entry,
)

log = logging.getLogger(__name__)

#: 保存互斥：冲突检查、写盘与运行态替换必须成对执行。
_SAVE_LOCK = threading.Lock()


def packages_root(settings: Settings) -> Path:
    """目录式 Skill 的根目录（与启动装载使用同一解析规则）。"""
    return resolve_packages_root(settings.skill_packages_root)


def _runtime() -> dict[str, Any]:
    packages = describe_package_skills()
    return {
        "package_count": len(packages),
        "effective_count": len(describe_skills()),
        "package_names": [item["name"] for item in packages],
    }


def read_packages(settings: Settings) -> dict[str, Any]:
    """读取标准 Agent Skill 清单 + 运行态，供管理面板展示。

    目录包清单每次从磁盘扫描：页面据此展示**包括随仓库发布在内**的全部
    ``SKILL.md`` 包，而不是只看运行态注册表。某个包解析失败会让本接口返回 400
    （与启动 fail closed 一致），避免页面把坏包显示成"不存在"。
    """
    root = packages_root(settings)
    return {
        "packages_root": str(root),
        "packages": [describe_package(item) for item in load_skill_packages(root)],
        "runtime": _runtime(),
        "deployment_enabled": bool(settings.skill_enabled),
    }


# --------------------------------------------------------- 目录式 Skill 包管理
def _package_text(document: dict[str, Any], key: str, *, required: bool = False) -> str:
    value = document.get(key, "")
    if not isinstance(value, str):
        raise SkillConfigError(f"{key} 必须是字符串")
    if required and not value.strip():
        raise SkillConfigError(f"{key} 不能为空")
    return value.strip()


def _skill_from_package_document(document: Any) -> Skill:
    if not isinstance(document, dict):
        raise SkillConfigError("Skill 包的请求体必须是 JSON 对象")
    skill = Skill(
        name=_package_text(document, "name", required=True),
        description=_package_text(document, "description", required=True),
        instruction=_package_text(document, "instruction", required=True),
        argument_hint=_package_text(document, "argument_hint"),
        default_arguments=_package_text(document, "default_arguments"),
    )
    return normalize_skill_entry(skill, label="目录式")


def _assert_package_name_available(skill: Skill, root: Path, *, create: bool) -> None:
    """目录包名称冲突检查：元命令与其它目录包共用一个命名空间。"""
    name = skill.name
    if name in META_COMMAND_NAMES:
        raise SkillConfigError(f"Skill 名称与内置元命令冲突: {name}")
    existing = {item.skill.name for item in load_skill_packages(root)}
    if create and name in existing:
        raise SkillConfigError(f"Skill 已存在：/{name}")
    if not create and name not in existing:
        raise SkillConfigError(f"Skill 不存在：/{name}")


def read_package(settings: Settings, name: str) -> dict[str, Any]:
    """读取单个目录包的完整内容（含正文），供面板编辑回填。"""
    package = find_skill_package(packages_root(settings), name)
    if package is None:
        raise SkillConfigError(f"Skill 不存在：/{name}")
    return describe_package(package, include_instruction=True)


def save_package(
    settings: Settings,
    path_name: str,
    document: Any,
    *,
    create: bool,
) -> dict[str, Any]:
    """新建或更新目录包，热应用后返回与 :func:`read_packages` 相同的结构。

    名称必须与 URL 中的 ``path_name`` 一致：目录名就是 Skill 名，允许两者
    不一致会让 ``skill_read`` 在运行时定位不到包。
    """
    skill = _skill_from_package_document(document)
    if skill.name != path_name.strip().lower():
        raise SkillConfigError(f"URL 名称 {path_name!r} 与请求体 name={skill.name!r} 不一致")
    root = packages_root(settings)

    with _SAVE_LOCK:
        # 冲突检查与写盘必须在同一把锁内：否则两个管理员同时新建同名包时，
        # 后一个会在"已存在"检查通过后覆盖前一个的 SKILL.md。
        _assert_package_name_available(skill, root, create=create)
        previous = current_package_skills()
        target = root / skill.name
        backup_text = ""
        if not create:
            backup_text = (target / "SKILL.md").read_text(encoding="utf-8")
        try:
            write_skill_package(root, skill, create=create)
            count = install_skills_from_root(root)
        except Exception:
            if create:
                shutil.rmtree(target, ignore_errors=True)
            else:
                (target / "SKILL.md").write_text(backup_text, encoding="utf-8")
            install_package_skills(previous)
            raise
        log.info(
            "目录式 Skill 已%s：/%s，path=%s，生效=%d",
            "创建" if create else "更新",
            skill.name,
            target,
            count,
        )
    return read_packages(settings)


def delete_package(settings: Settings, name: str) -> dict[str, Any]:
    """删除目录包并热应用；删除失败时把目录还原。

    目录先整体改名到隐藏备份名（扫描会跳过 ``.`` 开头的目录），重扫成功
    才真正删除。这样"重扫失败"与"删除失败"不会留下半份注册表。
    """
    root = packages_root(settings)

    with _SAVE_LOCK:
        target = resolve_package_dir(root, name)
        if target is None:
            raise SkillConfigError(f"Skill 不存在：/{name}")
        normalized = target.name
        previous = current_package_skills()
        backup = root / f".{normalized}.deleted"
        if backup.exists():
            shutil.rmtree(backup)
        target.rename(backup)
        try:
            install_skills_from_root(root)
        except Exception:
            backup.rename(target)
            install_package_skills(previous)
            raise
        shutil.rmtree(backup, ignore_errors=True)
        log.info("目录式 Skill 已删除：/%s", normalized)
    return read_packages(settings)


def bootstrap(settings: Settings) -> int:
    """启动时把目录式 Skill 装进运行时注册表，返回生效条数。

    包目录解析失败会抛错让启动失败（fail closed），避免"服务正常但
    SKILL.md 根本没加载"。
    """
    root = resolve_packages_root(settings.skill_packages_root)
    count = install_skills_from_root(root)
    log.info("已加载目录式 Skill：root=%s，生效=%d", root, count)
    return count


__all__ = [
    "SkillConfigError",
    "bootstrap",
    "delete_package",
    "packages_root",
    "read_package",
    "read_packages",
    "save_package",
]
