"""工作区抽屉后端：文件树与文件预览的纯逻辑 + API 集成测试。

重点验证浏览器这条**新入口**的安全边界：越界路径、符号链接、隐藏的敏感文件
（树里看不到，也不能靠直接拼 URL 读到）、体积与行数上限。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from server import workspace
from server.app import create_app


def _limits(settings: Settings) -> dict:
    """把配置转成 workspace 纯函数的关键字参数（测试里也走真实默认值）。"""
    return {
        "ignore_dirs": settings.web_workspace_ignore_dirs,
        "ignore_globs": settings.web_workspace_ignore_globs,
    }


def _tree(root: Path, settings: Settings, *, max_depth: int = 8, max_nodes: int = 2000) -> dict:
    return workspace.build_tree(
        root,
        **_limits(settings),
        max_depth=max_depth,
        max_nodes=max_nodes,
    )


def _read(root: Path, settings: Settings, path: str, *, max_bytes: int = 1_000_000, max_lines: int = 500) -> dict:
    return workspace.read_file(
        path,
        root,
        **_limits(settings),
        max_bytes=max_bytes,
        max_lines=max_lines,
    )


def _client(tmp_path: Path, settings: Settings) -> TestClient:
    """复用服务端测试的假模型装配：不联网、不需要 API Key。"""
    from fiagent.orchestration.factory import build_agent
    from tests.support import ScriptedChatModel, api_client

    checkpointer = build_checkpointer(settings)
    agent = build_agent(settings, model=ScriptedChatModel(script=[]), checkpointer=build_checkpointer(settings))
    return api_client(create_app(settings, checkpointer, agent=agent))


def _settings(tmp_path: Path, **overrides) -> Settings:

    values = {
        "_env_file": None,
        "workspace_root": tmp_path,
        "checkpointer_type": "memory",
        "web_sessions_path": tmp_path / "sessions.json",
        "web_frontend_dist": tmp_path / "no-dist",
        "agent_state_root": tmp_path / "state",
    }
    values.update(overrides)
    return Settings(**values)


def _user_root(tmp_path: Path) -> Path:
    """当前工作区根：单用户本地部署下就是配置里的 ``workspace_root``。"""
    return tmp_path


# ------------------------------------------------------------------ 纯逻辑：文件树
def test_tree_hides_noise_and_sensitive_files_but_keeps_template(tmp_path: Path, settings: Settings) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("x", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / ".env").write_text("MODEL_API_KEY=sk-real-secret", encoding="utf-8")
    (tmp_path / ".env.example").write_text("MODEL_API_KEY=sk-...", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")

    tree = _tree(tmp_path, settings)
    names = [node["name"] for node in tree["children"]]

    assert names == ["src", ".env.example", "notes.txt"], "目录在前、同层按名称排序、忽略依赖目录与敏感文件"
    assert tree["children"][0]["children"][0]["path"] == "src/main.py"
    assert tree["children"][0]["children"][0]["size"] > 0
    assert tree["path"] == "" and tree["absolute"] == str(tmp_path.resolve())
    assert tree["total_nodes"] == 4 and tree["truncated"] is False


def test_tree_depth_and_node_limits(tmp_path: Path, settings: Settings) -> None:
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "leaf.txt").write_text("x", encoding="utf-8")
    for index in range(5):
        (tmp_path / f"f{index}.txt").write_text("x", encoding="utf-8")

    by_depth = _tree(tmp_path, settings, max_depth=2)
    assert by_depth["truncated"] is True
    # max_depth=2：根 → a（递归一层）→ b（到此为止）
    a_node = by_depth["children"][0]
    assert a_node["name"] == "a"
    b_node = a_node["children"][0]
    assert b_node["name"] == "b" and b_node["children"] == []
    assert b_node["has_more"] is True, "超过深度的目录标记还有内容"

    by_nodes = _tree(tmp_path, settings, max_nodes=3)
    assert by_nodes["truncated"] is True
    assert by_nodes["total_nodes"] == 3


def test_tree_skips_symlink_pointing_outside(tmp_path: Path, settings: Settings) -> None:
    outside = tmp_path.parent / f"outside-{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    try:
        (tmp_path / "escape").symlink_to(outside, target_is_directory=True)
    # Windows 未开启开发者模式时无法创建软链
    except OSError as exc:
        pytest.skip(f"当前环境不支持创建目录符号链接：{exc}")
    (tmp_path / "ok.txt").write_text("ok", encoding="utf-8")

    names = [node["name"] for node in _tree(tmp_path, settings)["children"]]
    assert "escape" not in names
    assert names == ["ok.txt"]


# ------------------------------------------------------------------ 纯逻辑：读文件
def test_read_file_truncates_lines(tmp_path: Path, settings: Settings) -> None:
    (tmp_path / "many.txt").write_text("\n".join(f"line {i}" for i in range(10)), encoding="utf-8")

    result = _read(tmp_path, settings, "many.txt", max_lines=3)
    assert result["kind"] == "file"
    assert result["content"] == "line 0\nline 1\nline 2"
    assert result["total_lines"] == 10 and result["returned_lines"] == 3
    assert result["truncated"] is True


def test_read_file_guards_boundary_missing_and_special_kinds(tmp_path: Path, settings: Settings) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "app.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    outside = tmp_path.parent / f"secret-{tmp_path.name}.txt"
    outside.write_text("outside", encoding="utf-8")

    assert _read(tmp_path, settings, "src")["kind"] == "directory"
    assert _read(tmp_path, settings, "ghost.txt")["kind"] == "missing"
    assert _read(tmp_path, settings, "app.bin")["kind"] == "binary"
    assert _read(tmp_path, settings, "big.txt", max_bytes=10)["kind"] == "too_large"
    assert _read(tmp_path, settings, ".env")["kind"] == "forbidden"
    assert _read(tmp_path, settings, "../" + outside.name)["kind"] == "forbidden"
    assert _read(tmp_path, settings, str(outside))["kind"] == "forbidden"
    assert _read(tmp_path, settings, "src/../../" + outside.name)["kind"] == "forbidden"


def test_is_ignored_name_is_case_insensitive_and_keeps_template() -> None:
    limits = {"ignore_dirs": [".venv"], "ignore_globs": [".env*", "*.PNG"]}
    assert workspace.is_ignored_name(".VENV", **limits)
    assert workspace.is_ignored_name("shot.png", **limits)
    assert workspace.is_ignored_name(".env.local", **limits)
    assert not workspace.is_ignored_name(".env.example", **limits)
    assert not workspace.is_ignored_name("notes.txt", **limits)


# ------------------------------------------------------------------ API 集成
def test_workspace_endpoints_roundtrip(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = _user_root(tmp_path)
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    client = _client(tmp_path, settings)

    tree = client.get("/api/workspace/tree")
    assert tree.status_code == 200
    assert tree.json()["children"][0]["name"] == "src"

    preview = client.get("/api/workspace/file", params={"path": "src/app.py"})
    assert preview.status_code == 200
    assert preview.json()["content"] == "VALUE = 1"
    assert preview.json()["kind"] == "file"


def test_workspace_file_endpoint_error_mapping(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = _user_root(tmp_path)
    (root / "src").mkdir(parents=True)
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    (root / "app.bin").write_bytes(b"\x00\x01")
    client = _client(tmp_path, settings)

    assert client.get("/api/workspace/file", params={"path": "src"}).status_code == 400
    assert client.get("/api/workspace/file", params={"path": "ghost"}).status_code == 404
    assert client.get("/api/workspace/file", params={"path": ".env"}).status_code == 403
    assert client.get("/api/workspace/file", params={"path": "../outside"}).status_code == 403

    binary = client.get("/api/workspace/file", params={"path": "app.bin"})
    assert binary.status_code == 200
    assert binary.json()["kind"] == "binary" and binary.json()["content"] == ""


def test_workspace_ignore_config_applies_to_both_tree_and_file(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir(parents=True, exist_ok=True)
    settings = _settings(
        tmp_path, workspace_root=root, web_workspace_ignore_globs=["*.md"]
    )
    (root / "README.md").write_text("# doc", encoding="utf-8")
    (root / "main.py").write_text("print(1)", encoding="utf-8")
    client = _client(tmp_path, settings)

    names = [node["name"] for node in client.get("/api/workspace/tree").json()["children"]]
    assert names == ["main.py"]
    assert client.get("/api/workspace/file", params={"path": "README.md"}).status_code == 403