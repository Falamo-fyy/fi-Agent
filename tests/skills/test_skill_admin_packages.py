"""标准 Agent Skill 目录包的管理接口：列表、创建、更新、删除、冲突与热应用。

Skill 只有目录包一种来源（``skills/<name>/SKILL.md``）；管理面板的新建/编辑/
删除与随仓库发布的包完全同形态。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from fiagent.config import Settings
from fiagent.skills.registry import (
    SkillConfigError,
    describe_skills,
    reset_package_skills,
    resolve_command,
)
from server import skill_admin


@pytest.fixture(autouse=True)
def _isolate_registries() -> None:
    """Skill 注册表是进程级的，测试前后必须清空。"""
    reset_package_skills()
    yield
    reset_package_skills()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        skill_enabled=True,
        skill_packages_root=str(tmp_path / "skills"),
    )


def _payload(name: str = "ops-guide", **overrides) -> dict:
    document = {
        "name": name,
        "description": "经营统计日常巡检",
        "argument_hint": "<商户ID>",
        "default_arguments": "",
        "instruction": "任务：巡检 {arguments}，只输出结论与依据。",
    }
    document.update(overrides)
    return document


def _write_package(root: Path, name: str) -> Path:
    directory = root / name
    (directory / "references").mkdir(parents=True)
    (directory / "references" / "detail.md").write_text("# 资料\n", encoding="utf-8")
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: 仓库自带的 Skill\n---\n\n正文。\n",
        encoding="utf-8",
    )
    return directory


def test_read_packages_lists_repository_packages(tmp_path: Path) -> None:
    """面板必须看到随仓库发布的目录包，而不是只看运行态。"""
    settings = _settings(tmp_path)
    _write_package(Path(settings.skill_packages_root), "review-guide")
    skill_admin.bootstrap(settings)

    data = skill_admin.read_packages(settings)

    assert data["packages_root"] == str(Path(settings.skill_packages_root))
    assert [item["name"] for item in data["packages"]] == ["review-guide"]
    package = data["packages"][0]
    assert package["description"] == "仓库自带的 Skill"
    assert package["references"] == ["detail.md"]
    assert package["skill_file"].endswith("SKILL.md")
    # 列表接口不带正文，避免一次拉全量
    assert "instruction" not in package
    assert data["runtime"]["package_names"] == ["review-guide"]
    assert data["deployment_enabled"] is True
    assert "review-guide" in [item["name"] for item in describe_skills()]


def test_repository_review_skill_is_listed() -> None:
    """回归：随仓库发布的示例 Skill 必须出现在面板清单里。"""
    settings = Settings(
        _env_file=None,
        skill_enabled=True,
        skill_packages_root="skills",
    )

    data = skill_admin.read_packages(settings)

    names = [item["name"] for item in data["packages"]]
    assert "review" in names
    review = next(item for item in data["packages"] if item["name"] == "review")
    assert "审查" in review["description"]


def test_read_package_includes_instruction(tmp_path: Path) -> None:
    """编辑回填要拿到 SKILL.md 正文。"""
    settings = _settings(tmp_path)
    _write_package(Path(settings.skill_packages_root), "review-guide")

    detail = skill_admin.read_package(settings, "review-guide")

    assert detail["instruction"] == "正文。"
    assert detail["references"] == ["detail.md"]


def test_package_create_update_delete_applies_immediately(tmp_path: Path) -> None:
    """写目录包后立即出现在 /api/skills 与斜杠解析里，删除后同步摘除。"""
    settings = _settings(tmp_path)
    root = Path(settings.skill_packages_root)

    created = skill_admin.save_package(settings, "ops-guide", _payload(), create=True)
    assert (root / "ops-guide" / "SKILL.md").is_file()
    assert [item["name"] for item in created["packages"]] == ["ops-guide"]
    resolved = resolve_command("/ops-guide 123")
    assert resolved.kind == "skill"
    assert "巡检 123" in resolved.prompt
    assert resolved.skill is not None and resolved.skill.argument_hint == "<商户ID>"

    updated = skill_admin.save_package(
        settings,
        "ops-guide",
        _payload(description="更新后的说明", instruction="任务：{arguments} 已更新。"),
        create=False,
    )
    assert updated["packages"][0]["description"] == "更新后的说明"
    assert resolve_command("/ops-guide").skill is not None

    deleted = skill_admin.delete_package(settings, "ops-guide")
    assert deleted["packages"] == []
    assert not (root / "ops-guide").exists()
    assert resolve_command("/ops-guide").kind == "unknown"


@pytest.mark.parametrize(
    "document, message",
    [
        (_payload(name="help"), "元命令"),
        (_payload(name="ops-guide", instruction=""), "instruction 不能为空"),
        (_payload(name="ops-guide", description=""), "description 不能为空"),
        (_payload(name="1bad"), "非法 Skill 名称"),
    ],
)
def test_invalid_package_is_not_written(tmp_path: Path, document: dict, message: str) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(SkillConfigError, match=message):
        skill_admin.save_package(settings, document["name"], document, create=True)

    assert not (Path(settings.skill_packages_root) / document["name"]).exists()


def test_package_name_must_match_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(SkillConfigError, match="不一致"):
        skill_admin.save_package(settings, "other-name", _payload(), create=True)


def test_duplicate_package_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    skill_admin.save_package(settings, "ops-guide", _payload(), create=True)

    with pytest.raises(SkillConfigError, match="已存在"):
        skill_admin.save_package(settings, "ops-guide", _payload(), create=True)


def test_meta_command_name_is_rejected(tmp_path: Path) -> None:
    """元命令（help / skills / compact）不在注册表里，但名字同样不可占用。"""
    settings = _settings(tmp_path)

    with pytest.raises(SkillConfigError, match="元命令"):
        skill_admin.save_package(settings, "help", _payload(name="help"), create=True)

    assert not (Path(settings.skill_packages_root) / "help").exists()


def test_path_traversal_name_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(SkillConfigError, match="非法 Skill 名称"):
        skill_admin.read_package(settings, "..")


def test_package_http_endpoints_roundtrip(tmp_path: Path) -> None:
    """Java 网关转发到的是 /api/skill-admin/packages：路由与状态码必须固定。"""
    from fiagent.orchestration.factory import build_agent
    from fiagent.orchestration.runtime import build_checkpointer
    from server.app import create_app
    from tests.support import ScriptedChatModel, api_client

    settings = _settings(tmp_path).model_copy(
        update={
            "workspace_root": tmp_path,
            "checkpointer_type": "memory",
            "web_sessions_path": tmp_path / "sessions.json",
            "web_frontend_dist": tmp_path / "no-dist",
            "agent_state_root": tmp_path / "state",
        }
    )
    agent = build_agent(
        settings, model=ScriptedChatModel(script=[]), checkpointer=build_checkpointer(settings)
    )

    with api_client(create_app(settings, build_checkpointer(settings), agent=agent)) as client:
        created = client.post("/api/skill-admin/packages", json=_payload())
        assert created.status_code == 200
        assert created.json()["packages"][0]["name"] == "ops-guide"

        listing = client.get("/api/skill-admin/packages")
        assert listing.status_code == 200
        assert listing.json()["runtime"]["package_names"] == ["ops-guide"]

        detail = client.get("/api/skill-admin/packages/ops-guide")
        assert detail.status_code == 200
        assert detail.json()["instruction"].startswith("任务：")

        updated = client.put(
            "/api/skill-admin/packages/ops-guide",
            json=_payload(description="更新"),
        )
        assert updated.status_code == 200
        assert updated.json()["packages"][0]["description"] == "更新"

        # 旧版整表读写接口已删除
        assert client.get("/api/skill-admin").status_code == 404
        assert client.put("/api/skill-admin", json={}).status_code == 404

        bad = client.post("/api/skill-admin/packages", json=_payload(name="help"))
        assert bad.status_code == 400

        deleted = client.delete("/api/skill-admin/packages/ops-guide")
        assert deleted.status_code == 200
        assert deleted.json()["packages"] == []
        assert client.get("/api/skill-admin/packages/ops-guide").status_code == 400
