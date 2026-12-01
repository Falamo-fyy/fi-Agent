"""Web 会话注册表（server.sessions）单测：纯文件逻辑，不依赖 Web 框架。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from server import sessions


def test_create_and_list_order(tmp_path: Path) -> None:
    """新建多个会话后按最近更新倒序排列。"""
    registry = tmp_path / "sessions.json"
    first = sessions.create_session(registry, thread_id="t1", title="第一个")
    second = sessions.create_session(registry, thread_id="t2")
    assert first["id"] == "t1"
    # 缺省标题
    assert second["title"] == sessions.DEFAULT_TITLE

    items = sessions.list_sessions(registry)
    # t2 更新时间更新
    assert [item["id"] for item in items] == ["t2", "t1"]


def test_touch_moves_session_to_top(tmp_path: Path) -> None:
    """在旧会话里继续提问后，它应该排到列表最前（"最近更新倒序"的实际含义）。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="t1", title="旧会话")
    sessions.create_session(registry, thread_id="t2", title="新会话")
    assert [item["id"] for item in sessions.list_sessions(registry)] == ["t2", "t1"]

    sessions.touch_session(registry, "t1", first_prompt="继续")
    assert [item["id"] for item in sessions.list_sessions(registry)] == ["t1", "t2"]


def test_touch_is_monotonic_under_coarse_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """固定时钟下（模拟 Windows 粗精度）刷新时间仍严格递增，会话确实置顶。"""
    monkeypatch.setattr(sessions, "_now", lambda: 1000.0)
    registry = tmp_path / "sessions.json"
    first = sessions.create_session(registry, thread_id="t1", title="旧会话")
    second = sessions.create_session(registry, thread_id="t2", title="新会话")
    assert first["updated_at"] == second["updated_at"] == 1000.0

    touched = sessions.touch_session(registry, "t1", first_prompt="继续")
    assert touched["updated_at"] > second["updated_at"]
    assert [item["id"] for item in sessions.list_sessions(registry)] == ["t1", "t2"]


def test_touch_updates_timestamp_and_title(tmp_path: Path) -> None:
    """首次提问把默认标题替换为首条提问的截断形式；再次提问不改标题。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="t1")

    entry = sessions.touch_session(registry, "t1", first_prompt="帮我删除 build 目录并清理缓存所有相关文件与依赖")
    assert entry["title"].endswith("…")
    assert entry["title"] != sessions.DEFAULT_TITLE

    entry_again = sessions.touch_session(registry, "t1", first_prompt="第二次提问")
    # 标题只在首次生成
    assert entry_again["title"] == entry["title"]


def test_get_rename_remove(tmp_path: Path) -> None:
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="t1")

    assert sessions.get_session(registry, "t1") is not None
    assert sessions.get_session(registry, "ghost") is None

    renamed = sessions.rename_session(registry, "t1", "重命名后的会话")
    assert renamed is not None and renamed["title"] == "重命名后的会话"
    assert sessions.rename_session(registry, "ghost", "x") is None

    assert sessions.remove_session(registry, "t1") is True
    assert sessions.remove_session(registry, "t1") is False
    assert sessions.list_sessions(registry) == []


def test_corrupted_registry_falls_back_to_empty(tmp_path: Path) -> None:
    """注册表损坏时不抛异常，视作空表（保证服务可用）。"""
    registry = tmp_path / "sessions.json"
    registry.write_text("{broken json", encoding="utf-8")
    assert sessions.list_sessions(registry) == []
    # 且能继续写入；坏文件已改名，避免每次请求重复解析
    sessions.create_session(registry, thread_id="t1")
    assert len(sessions.list_sessions(registry)) == 1
    assert not registry.exists()


def test_legacy_json_is_migrated_once(tmp_path: Path) -> None:
    """旧 sessions.json 首次访问时导入 sessions.db，并保留 .migrated.bak。"""
    registry = tmp_path / "sessions.json"
    registry.write_text(
        json.dumps(
            {
                "u1-aaaa": {"id": "u1-aaaa", "title": "旧会话", "created_at": 1.0, "updated_at": 2.0},
                "u1-bbbb": {"id": "u1-bbbb", "title": "更新的", "created_at": 3.0, "updated_at": 4.0},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    items = sessions.list_sessions(registry)
    assert [item["id"] for item in items] == ["u1-bbbb", "u1-aaaa"]
    assert (tmp_path / "sessions.db").exists()
    backup = tmp_path / "sessions.json.migrated.bak"
    assert backup.exists()

    # 再次读取不会重复导入，也不会覆盖新建的会话
    sessions.create_session(registry, thread_id="u1-cccc", title="新增")
    assert len(sessions.list_sessions(registry)) == 3


def test_concurrent_writes_do_not_lose_updates(tmp_path: Path) -> None:
    """多线程同时新建会话，全部记录都应保留。

    回归目标有两个：JSON 整表重写会互相覆盖；库里切 WAL 时短连接会被降级成
    只读（``attempt to write a readonly database``）。本用例在 8 线程下能同时
    覆盖这两点。
    """
    from concurrent.futures import ThreadPoolExecutor

    registry = tmp_path / "sessions.json"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: sessions.create_session(registry, thread_id=f"t{i}"), range(40)))
    assert len(sessions.list_sessions(registry)) == 40


def test_session_model_mapping_roundtrip(tmp_path: Path) -> None:
    """会话使用的模型与 principal 落库，重复写入覆盖而非新增行。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="t1")

    assert sessions.get_session_model(registry, "t1") is None
    sessions.set_session_model(registry, "t1", "custom:abc", "u1")
    assert sessions.get_session_model(registry, "t1") == {
        "model_id": "custom:abc",
        "principal": "u1",
    }

    sessions.set_session_model(registry, "t1", "custom:def", "u1")
    assert sessions.get_session_model(registry, "t1")["model_id"] == "custom:def"


def test_remove_session_cascades_model_mapping(tmp_path: Path) -> None:
    """删除会话必须同时删除模型映射，否则同名 thread 会读到上一次的模型。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="t1")
    sessions.set_session_model(registry, "t1", "custom:abc", "u1")

    assert sessions.remove_session(registry, "t1") is True
    assert sessions.get_session_model(registry, "t1") is None


def test_remove_session_model_directly(tmp_path: Path) -> None:
    """单独删除映射的入口（ModelRegistry.forget 使用）。"""
    registry = tmp_path / "sessions.json"
    sessions.set_session_model(registry, "t1", "custom:abc", "u1")

    sessions.remove_session_model(registry, "t1")

    assert sessions.get_session_model(registry, "t1") is None
