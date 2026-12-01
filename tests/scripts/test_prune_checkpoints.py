"""清理脚本（scripts/prune_checkpoints.py）的离线行为测试。

不需要真实数据库：用一个按 SQL 文本应答的假 saver 覆盖两件事——
schema 版本不一致必须拒绝运行；``--all`` 按 thread 分页而不是一次性拉全库。
"""

from __future__ import annotations

from typing import Any

import pytest

from fiagent.config import Settings
from scripts.dev import prune_checkpoints as prune


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _Conn:
    def __init__(self, script) -> None:
        self._script = script

    def execute(self, sql: str, params: Any = None) -> _Cursor:
        return _Cursor(self._script(sql, params))

    def __enter__(self) -> "_Conn":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _Pool:
    def __init__(self, script) -> None:
        self._script = script
        self.closed = False

    def connection(self) -> _Conn:
        return _Conn(self._script)

    def close(self) -> None:
        self.closed = True


class _Saver:
    """最小假 saver：``conn.connection()`` + ``MIGRATIONS`` + 记录 prune 调用。"""

    MIGRATIONS = ["m0", "m1", "m2", "m3"]

    def __init__(self, script) -> None:
        self.conn = _Pool(script)
        self.pruned: list[tuple[list[str], str]] = []

    def prune(self, thread_ids: list[str], *, strategy: str) -> None:
        self.pruned.append((list(thread_ids), strategy))


def _versioned(stored_version: int | None, threads: list[str] | None = None):
    """按 SQL 文本应答：迁移版本 + 分页 thread 列表。"""

    def script(sql: str, params: Any) -> list[dict[str, Any]]:
        if "to_regclass" in sql:
            return [{"ok": stored_version is not None}]
        if "FROM checkpoint_migrations" in sql:
            return [] if stored_version is None else [{"v": stored_version}]
        if "DISTINCT thread_id" in sql:
            last, limit = params
            remaining = [item for item in (threads or []) if item > last]
            return [{"thread_id": item} for item in remaining[:limit]]
        raise AssertionError(f"未预期的 SQL：{sql}")

    return script


def _settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        agent_state_root=tmp_path / "state",
        checkpointer_type="postgres",
        agent_checkpoint_dsn="postgresql://agent:secret@127.0.0.1:5432/ftesttool",
    )


def test_version_mismatch_is_refused() -> None:
    saver = _Saver(_versioned(stored_version=2))
    with pytest.raises(prune.PruneRefused, match="期望 3"):
        prune._assert_schema_matches(saver)


def test_missing_migration_table_is_refused() -> None:
    saver = _Saver(_versioned(stored_version=None))
    with pytest.raises(prune.PruneRefused):
        prune._assert_schema_matches(saver)


def test_matching_version_passes() -> None:
    saver = _Saver(_versioned(stored_version=3))
    assert prune._assert_schema_matches(saver) == 3


def test_main_refuses_without_touching_threads(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """版本不一致时退出码 3，且不调用任何 prune。"""
    saver = _Saver(_versioned(stored_version=1, threads=["u1-aaaa"]))
    monkeypatch.setattr(prune, "get_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(prune, "build_checkpointer", lambda settings: saver)

    code = prune.main(["--all", "--keep", "0"])

    assert code == 3
    assert saver.pruned == []
    assert "拒绝运行" in capsys.readouterr().out


def test_all_pages_through_threads(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--all 分页拉取：每页 2 个，共 5 个 thread，逐页清理。"""
    threads = [f"u1-{index:04x}" for index in range(5)]
    saver = _Saver(_versioned(stored_version=3, threads=threads))
    monkeypatch.setattr(prune, "get_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(prune, "build_checkpointer", lambda settings: saver)

    code = prune.main(["--all", "--keep", "0", "--page-size", "2"])

    assert code == 0
    assert [item[0] for item in saver.pruned] == [[thread] for thread in threads]
    assert all(strategy == "delete" for _, strategy in saver.pruned)


def test_thread_batches_stops_on_empty_page() -> None:
    saver = _Saver(_versioned(stored_version=3, threads=[]))
    assert list(prune._thread_batches(saver, 10)) == []
