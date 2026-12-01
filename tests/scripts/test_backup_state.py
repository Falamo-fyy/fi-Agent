"""状态备份脚本（scripts/backup_state.py）行为测试。

覆盖两条关键契约：sqlite 模式产出可恢复的库里快照；postgres 模式缺
``pg_dump`` 时必须失败退出，而不是打印"备份完成"。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fiagent.config import Settings
from scripts.dev import backup_state


def _settings(tmp_path: Path, **overrides) -> Settings:
    values: dict = {
        "_env_file": None,
        "workspace_root": tmp_path,
        "agent_state_root": tmp_path / "state",
        "web_model_profiles_dir": tmp_path / "profiles",
    }
    values.update(overrides)
    return Settings(**values)


def _seed_state(settings: Settings) -> None:
    """造一个用户的状态目录：sessions.db + checkpoints.sqlite + models.json。"""
    from server import sessions

    state_dir = settings.agent_state_root / "u1"
    state_dir.mkdir(parents=True)
    sessions.create_session(state_dir / "sessions.json", thread_id="u1-aaaa")

    import sqlite3

    conn = sqlite3.connect(str(state_dir / "checkpoints.sqlite"))
    try:
        conn.execute("CREATE TABLE checkpoints(thread_id TEXT)")
        conn.execute("INSERT INTO checkpoints VALUES('u1-aaaa')")
        conn.commit()
    finally:
        conn.close()

    profile_dir = settings.web_model_profiles_dir / "u1"
    profile_dir.mkdir(parents=True)
    (profile_dir / "models.json").write_text(
        json.dumps({"version": 2, "profiles": []}), encoding="utf-8"
    )


def test_sqlite_mode_copies_both_databases(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _seed_state(settings)

    target = backup_state.backup(settings, tmp_path / "backup", keep=3)

    assert (target / "state" / "u1" / "sessions.db").exists()
    assert (target / "state" / "u1" / "checkpoints.sqlite").exists()
    assert (target / "model-profiles" / "u1" / "models.json").exists()
    assert not (target / backup_state.PG_DUMP_NAME).exists()


def test_postgres_mode_without_pg_dump_fails_and_leaves_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺 pg_dump 时必须失败：不产出半成品快照，main 返回非零。"""
    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn="postgresql://agent:secret@127.0.0.1:5432/ftesttool",
    )
    _seed_state(settings)
    monkeypatch.setattr(backup_state.shutil, "which", lambda _name: None)

    with pytest.raises(backup_state.BackupError, match="pg_dump"):
        backup_state.backup(settings, tmp_path / "backup", keep=3)
    assert list((tmp_path / "backup").iterdir()) == []

    monkeypatch.setattr(backup_state, "get_settings", lambda: settings)
    code = backup_state.main(
        ["--output", str(tmp_path / "backup2"), "--state-root", str(settings.agent_state_root)]
    )
    assert code == 2
    assert not (tmp_path / "backup2").exists() or list((tmp_path / "backup2").iterdir()) == []


def test_postgres_mode_calls_pg_dump_with_expected_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn="postgresql://agent:secret@127.0.0.1:5432/ftesttool",
    )
    _seed_state(settings)
    monkeypatch.setattr(backup_state.shutil, "which", lambda _name: "pg_dump")

    captured: dict = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        destination = next(item for item in command if item.startswith("--file="))
        Path(destination.removeprefix("--file=")).write_text("-- dump", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(backup_state.subprocess, "run", fake_run)

    target = backup_state.backup(settings, tmp_path / "backup", keep=3)

    dump = target / backup_state.PG_DUMP_NAME
    assert dump.exists()
    for table in backup_state.PG_TABLES:
        assert f"--table={table}" in captured["command"]
    # 连接串含口令，只经 --dbname 传入，不出现在命令行其它位置
    assert any(item.startswith("--dbname=postgresql://") for item in captured["command"])


def test_pg_dump_failure_is_not_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn="postgresql://agent:secret@127.0.0.1:5432/ftesttool",
    )
    _seed_state(settings)
    monkeypatch.setattr(backup_state.shutil, "which", lambda _name: "pg_dump")
    monkeypatch.setattr(
        backup_state.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "connection refused"),
    )

    with pytest.raises(backup_state.BackupError, match="connection refused"):
        backup_state.backup(settings, tmp_path / "backup", keep=3)
    assert list((tmp_path / "backup").iterdir()) == []
