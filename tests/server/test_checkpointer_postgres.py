"""PostgreSQL checkpointer 的单元测试（不需要真实数据库）。

集成测试见 ``test_checkpointer_postgres_integration.py``（需 ``AGENT_TEST_PG_DSN``）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from fiagent.config import Settings
from fiagent.orchestration.runtime import CheckpointerConfigError, build_checkpointer


def _settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        agent_state_root=tmp_path / "state",
        **overrides,
    )


def test_postgres_requires_dsn(tmp_path: Path) -> None:
    """postgres 模式没有 DSN 时必须在构建阶段失败，不能静默回退。"""
    settings = _settings(tmp_path, checkpointer_type="postgres")
    with pytest.raises(CheckpointerConfigError, match="AGENT_CHECKPOINT_DSN"):
        build_checkpointer(settings)


def test_postgres_builds_saver_with_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DSN 存在时使用 ConnectionPool + PostgresSaver，并执行一次 setup。"""
    import langgraph.checkpoint.postgres as postgres_module
    import psycopg_pool
    from psycopg.rows import dict_row

    captured: dict = {}

    class FakePool:
        def __init__(self, dsn: str, **kwargs) -> None:
            captured["dsn"] = dsn
            captured["kwargs"] = kwargs

        def close(self) -> None:
            captured["closed"] = True

    class FakeSaver:
        def __init__(self, conn) -> None:
            self.conn = conn
            captured["saver"] = self

        def setup(self) -> None:
            captured["setup"] = True

    monkeypatch.setattr(psycopg_pool, "ConnectionPool", FakePool)
    monkeypatch.setattr(postgres_module, "PostgresSaver", FakeSaver)

    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/ftesttool"),
        agent_checkpoint_pool_size=7,
    )
    saver = build_checkpointer(settings)

    assert isinstance(saver, FakeSaver)
    assert captured["dsn"] == "postgresql://agent:secret@127.0.0.1:5432/ftesttool"
    assert captured["kwargs"]["max_size"] == 7
    assert captured["kwargs"]["max_idle"] == 300.0
    assert captured["kwargs"]["kwargs"] == {"autocommit": True, "row_factory": dict_row}
    assert captured["setup"] is True


def test_postgres_skip_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AGENT_CHECKPOINT_SKIP_SETUP=true 时不调用 setup()。"""
    import langgraph.checkpoint.postgres as postgres_module
    import psycopg_pool

    captured: dict = {}

    class FakePool:
        def __init__(self, dsn: str, **kwargs) -> None:
            pass

        def close(self) -> None:
            captured["closed"] = True

    class FakeSaver:
        def __init__(self, conn) -> None:
            pass

        def setup(self) -> None:
            captured["setup"] = True

    monkeypatch.setattr(psycopg_pool, "ConnectionPool", FakePool)
    monkeypatch.setattr(postgres_module, "PostgresSaver", FakeSaver)

    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/ftesttool"),
        agent_checkpoint_skip_setup=True,
    )
    build_checkpointer(settings)
    assert "setup" not in captured


def test_postgres_setup_failure_closes_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """建表失败时抛可读异常并释放连接池。"""
    import langgraph.checkpoint.postgres as postgres_module
    import psycopg_pool

    captured: dict = {}

    class FakePool:
        def __init__(self, dsn: str, **kwargs) -> None:
            pass

        def close(self) -> None:
            captured["closed"] = True

    class FakeSaver:
        def __init__(self, conn) -> None:
            pass

        def setup(self) -> None:
            raise RuntimeError("permission denied for schema agent")

    monkeypatch.setattr(psycopg_pool, "ConnectionPool", FakePool)
    monkeypatch.setattr(postgres_module, "PostgresSaver", FakeSaver)

    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/ftesttool"),
    )
    with pytest.raises(CheckpointerConfigError, match="初始化 PostgreSQL 检查点表失败"):
        build_checkpointer(settings)
    assert captured["closed"] is True


def test_checkpointer_pool_shares_postgres_saver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """postgres 模式下所有用户共享同一个 saver，forget 不会丢弃它。"""
    from server.isolation import CheckpointerPool

    sentinel = object()
    monkeypatch.setattr(
        "fiagent.orchestration.runtime.build_checkpointer", lambda settings, **kwargs: sentinel
    )
    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/ftesttool"),
    )
    pool = CheckpointerPool(settings)

    assert pool.get("u1") is sentinel
    assert pool.get("u2") is sentinel
    pool.forget("u1")
    assert pool.get("u2") is sentinel


def test_default_checkpointer_is_unchanged(tmp_path: Path) -> None:
    """不显式配置时仍是 memory，行为与改动前一致。"""
    from langgraph.checkpoint.memory import InMemorySaver

    settings = _settings(tmp_path)
    assert settings.checkpointer_type == "memory"
    assert isinstance(build_checkpointer(settings), InMemorySaver)


def test_create_app_fails_fast_without_dsn(tmp_path: Path) -> None:
    """postgres 模式缺 DSN 时，应用装配阶段即失败（不等到第一个请求）。"""
    from server.app import create_app

    settings = _settings(
        tmp_path,
        checkpointer_type="postgres",
        web_frontend_dist=tmp_path / "no-dist",
        web_sessions_path=tmp_path / "sessions.json",
    )
    with pytest.raises(CheckpointerConfigError, match="AGENT_CHECKPOINT_DSN"):
        create_app(settings)
