"""会话保留期清理（server.retention）单测：默认 3 天，可配置关闭。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fiagent.config import Settings
from server import retention, sessions


def _settings(state_root: Path, *, days: int) -> Settings:
    return Settings(
        _env_file=None,
        agent_state_root=state_root,
        agent_session_retention_days=days,
    )


def _age(registry: Path, thread_id: str, updated_at: float) -> None:
    conn = sqlite3.connect(str(sessions._db_path(registry)))
    try:
        conn.execute("UPDATE session SET updated_at=? WHERE thread_id=?", (updated_at, thread_id))
        conn.commit()
    finally:
        conn.close()


def test_only_expired_sessions_are_removed(tmp_path: Path) -> None:
    state = tmp_path / "state"
    user_dir = state / "u1"
    user_dir.mkdir(parents=True)
    registry = user_dir / "sessions.json"

    sessions.create_session(registry, thread_id="u1-old", title="旧")
    sessions.create_session(registry, thread_id="u1-new", title="新")
    now = 1_000_000.0
    _age(registry, "u1-old", now - 10 * 86_400)

    removed = retention.purge_expired(_settings(state, days=3), now=now)

    assert removed == 1
    assert [item["id"] for item in sessions.list_sessions(registry)] == ["u1-new"]


def test_zero_days_disables_cleanup(tmp_path: Path) -> None:
    state = tmp_path / "state"
    user_dir = state / "u1"
    user_dir.mkdir(parents=True)
    registry = user_dir / "sessions.json"
    sessions.create_session(registry, thread_id="u1-old")
    _age(registry, "u1-old", 0.0)

    assert retention.purge_expired(_settings(state, days=0), now=1_000_000.0) == 0
    assert len(sessions.list_sessions(registry)) == 1


def test_broken_user_directory_does_not_stop_other_users(tmp_path: Path) -> None:
    state = tmp_path / "state"
    broken = state / "u1"
    broken.mkdir(parents=True)
    # 用一个不可读的路径占位：sessions 会把损坏文件当成空表，不应该抛错
    (broken / "sessions.json").write_text("{broken", encoding="utf-8")

    healthy = state / "u2"
    healthy.mkdir(parents=True)
    registry = healthy / "sessions.json"
    sessions.create_session(registry, thread_id="u2-old")
    _age(registry, "u2-old", 0.0)

    assert retention.purge_expired(_settings(state, days=3), now=1_000_000.0) == 1
