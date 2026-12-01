"""目录式 Skill 包测试（fiagent/skill_packages.py，不需要模型与网络）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from fiagent.config import Settings
from fiagent.skills.packages import (
    MAX_SKILL_LINES,
    load_skill_packages,
    parse_skill_text,
    read_reference,
    resolve_packages_root,
)
from fiagent.skills.registry import (
    MAX_INSTRUCTION_CHARS,
    Skill,
    SkillConfigError,
    effective_registry,
    install_package_skills,
    reset_package_skills,
)
from fiagent.tools.skill_read import skill_read
from tests.support import make_tool_runtime


@pytest.fixture(autouse=True)
def _isolate_registries() -> None:
    """目录式 Skill 是进程级注册表，测试前后必须清空。"""
    reset_package_skills()
    yield
    reset_package_skills()


def _write_package(
    root: Path,
    name: str = "demo",
    *,
    body: str = "# 正文\n\n按步骤执行。",
    description: str = "演示用 Skill",
    extra_frontmatter: str = "",
) -> Path:
    directory = root / name
    references = directory / "references"
    references.mkdir(parents=True)
    (references / "detail.md").write_text("# 详细资料\n\n内容第一行。", encoding="utf-8")
    text = (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"{extra_frontmatter}"
        "---\n\n"
        f"{body}\n"
    )
    (directory / "SKILL.md").write_text(text, encoding="utf-8")
    return directory


# ------------------------------------------------------------------ frontmatter
def test_parse_reads_frontmatter_and_body() -> None:
    meta, body = parse_skill_text(
        "---\n"
        "name: demo\n"
        "description: '带引号的说明'\n"
        "argument_hint: <参数>\n"
        "unknown: 忽略\n"
        "---\n\n"
        "# 标题\n\n正文。\n"
    )
    assert meta["name"] == "demo"
    assert meta["description"] == "带引号的说明"
    assert meta["argument_hint"] == "<参数>"
    assert "unknown" not in meta
    assert body == "# 标题\n\n正文。"


@pytest.mark.parametrize(
    "text",
    [
        "没有 frontmatter\n",
        "---\nname: demo\n---\n\n正文",
        "---\nname: demo\n---\n\n   \n",
        "---\ndescription: 只有说明\n---\n\n正文",
        "---\nname demo\n---\n\n正文",
    ],
)
def test_parse_rejects_invalid_documents(text: str) -> None:
    with pytest.raises(SkillConfigError):
        parse_skill_text(text, source="SKILL.md")


def test_parse_rejects_too_many_lines() -> None:
    body = "\n".join(f"第 {index} 行" for index in range(MAX_SKILL_LINES + 1))
    text = f"---\nname: demo\ndescription: 说明\n---\n\n{body}"
    with pytest.raises(SkillConfigError, match="行"):
        parse_skill_text(text)


def test_parse_rejects_oversized_instruction() -> None:
    body = "字" * (MAX_INSTRUCTION_CHARS + 1)
    text = f"---\nname: demo\ndescription: 说明\n---\n\n{body}"
    with pytest.raises(SkillConfigError, match="字符"):
        parse_skill_text(text)


# ------------------------------------------------------------------ 装载
def test_load_skips_directories_without_skill_file(tmp_path: Path) -> None:
    _write_package(tmp_path)
    (tmp_path / "not-a-skill").mkdir()
    (tmp_path / ".hidden").mkdir()
    packages = load_skill_packages(tmp_path)
    assert [item.skill.name for item in packages] == ["demo"]
    assert packages[0].skill.argument_hint == ""
    assert packages[0].root == tmp_path / "demo"


def test_load_missing_root_returns_empty(tmp_path: Path) -> None:
    assert load_skill_packages(tmp_path / "missing") == []


def test_load_rejects_name_directory_mismatch(tmp_path: Path) -> None:
    _write_package(tmp_path, "demo")
    skill_file = tmp_path / "demo" / "SKILL.md"
    skill_file.write_text(
        skill_file.read_text(encoding="utf-8").replace("name: demo", "name: other"),
        encoding="utf-8",
    )
    with pytest.raises(SkillConfigError, match="目录名"):
        load_skill_packages(tmp_path)


def test_load_rejects_illegal_name(tmp_path: Path) -> None:
    directory = tmp_path / "1bad"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        "---\nname: 1bad\ndescription: 说明\n---\n\n正文", encoding="utf-8"
    )
    with pytest.raises(SkillConfigError):
        load_skill_packages(tmp_path)


def test_resolve_packages_root_defaults_to_repo(tmp_path: Path) -> None:
    assert resolve_packages_root("") == resolve_packages_root("skills")
    assert resolve_packages_root(str(tmp_path)) == tmp_path
    assert resolve_packages_root("skills") == resolve_packages_root("./skills")


# ------------------------------------------------------------------ 参考资料
def test_read_reference_accepts_relative_and_prefixed_path(tmp_path: Path) -> None:
    _write_package(tmp_path)
    plain = read_reference(tmp_path, "demo", "detail.md", max_chars=1000, max_bytes=1000)
    prefixed = read_reference(
        tmp_path, "demo", "references/detail.md", max_chars=1000, max_bytes=1000
    )
    assert plain == prefixed
    assert plain.startswith("[skill_read] demo/references/detail.md\n")
    assert "内容第一行" in plain


def test_read_reference_truncates_and_warns(tmp_path: Path) -> None:
    _write_package(tmp_path)
    text = read_reference(tmp_path, "demo", "detail.md", max_chars=5, max_bytes=1000)
    assert "已截断" in text


@pytest.mark.parametrize(
    "path",
    [
        "../SKILL.md",
        "references/../SKILL.md",
        "C:/Windows/win.ini",
        "detail.txt",
        "",
    ],
)
def test_read_reference_rejects_unsafe_paths(tmp_path: Path, path: str) -> None:
    _write_package(tmp_path)
    with pytest.raises(SkillConfigError):
        read_reference(tmp_path, "demo", path, max_chars=1000, max_bytes=1000)


def test_read_reference_reports_available_files(tmp_path: Path) -> None:
    _write_package(tmp_path)
    with pytest.raises(SkillConfigError, match="可用：detail.md"):
        read_reference(tmp_path, "demo", "missing.md", max_chars=1000, max_bytes=1000)


def test_read_reference_rejects_oversized_file(tmp_path: Path) -> None:
    _write_package(tmp_path)
    with pytest.raises(SkillConfigError, match="字节"):
        read_reference(tmp_path, "demo", "detail.md", max_chars=1000, max_bytes=1)


def test_read_reference_requires_references_directory(tmp_path: Path) -> None:
    directory = tmp_path / "empty"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        "---\nname: empty\ndescription: 说明\n---\n\n正文", encoding="utf-8"
    )
    with pytest.raises(SkillConfigError, match="references"):
        read_reference(tmp_path, "empty", "detail.md", max_chars=1000, max_bytes=1000)


# ------------------------------------------------------------------ 工具包装
def test_skill_read_tool_resolves_package_root_from_settings(tmp_path: Path) -> None:
    _write_package(tmp_path)
    settings = Settings(_env_file=None, skill_packages_root=str(tmp_path))
    result = skill_read.invoke(
        {
            "name": "demo",
            "path": "detail.md",
            "runtime": make_tool_runtime(settings),
        }
    )
    assert result.startswith("[skill_read] demo/references/detail.md")
    assert "内容第一行" in result


def test_skill_read_tool_returns_error_text_instead_of_raising(tmp_path: Path) -> None:
    _write_package(tmp_path)
    settings = Settings(_env_file=None, skill_packages_root=str(tmp_path))
    result = skill_read.invoke(
        {
            "name": "demo",
            "path": "../SKILL.md",
            "runtime": make_tool_runtime(settings),
        }
    )
    assert result.startswith("[skill_read] ")
    assert "越界" in result


# ------------------------------------------------------------------ 注册表合并
def test_install_package_skill_appears_in_effective_registry(tmp_path: Path) -> None:
    _write_package(tmp_path)
    package = load_skill_packages(tmp_path)[0]
    assert install_package_skills([package.skill]) == 1
    assert effective_registry()["demo"].instruction.startswith("# 正文")


def test_duplicate_package_names_are_rejected(tmp_path: Path) -> None:
    """同批装载出现重名（不同目录同名 frontmatter）时整批拒绝。"""
    _write_package(tmp_path)
    package = load_skill_packages(tmp_path)[0]
    with pytest.raises(SkillConfigError, match="重复"):
        install_package_skills([package.skill, package.skill])
    assert effective_registry() == {}
