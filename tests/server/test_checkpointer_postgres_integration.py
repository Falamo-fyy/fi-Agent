"""PostgreSQL checkpointer 集成测试。

需要外部 PostgreSQL；通过 ``AGENT_TEST_PG_DSN`` 提供连接串，例如::

    set AGENT_TEST_PG_DSN=postgresql://agent_user:secret@192.168.0.8:5432/ftesttool
    uv run pytest -o addopts="" -q -m integration tests/test_checkpointer_postgres_integration.py

测试会创建一个临时 schema 并在结束后删除，不会污染 ``public``。
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from server.app import create_app
from tests.support import ScriptedChatModel, api_client

psycopg = pytest.importorskip("psycopg")
from psycopg.conninfo import make_conninfo  # noqa: E402

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("AGENT_TEST_PG_DSN"),
        reason="需要 AGENT_TEST_PG_DSN 指向可写的 PostgreSQL",
    ),
]

TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


@pytest.fixture
def pg_dsn() -> Iterator[str]:
    """返回 search_path 指向测试 schema 的 DSN；结束后清理。

    默认创建临时 schema。若数据库账号没有 ``CREATE SCHEMA`` 权限，可设置
    ``AGENT_TEST_PG_SCHEMA=public``（或任意已有 schema）复用现有 schema；
    此时只删除测试前不存在的 checkpoint 表，不会动已有数据。
    """
    base_dsn = os.environ["AGENT_TEST_PG_DSN"]
    fixed_schema = os.environ.get("AGENT_TEST_PG_SCHEMA")

    if fixed_schema:
        schema = fixed_schema
        existing = _existing_checkpoint_tables(base_dsn, schema)
        scoped = make_conninfo(base_dsn, options=f"-c search_path={schema}")
        try:
            yield scoped
        finally:
            _drop_created_tables(base_dsn, schema, existing)
        return

    schema = f"agent_test_{uuid.uuid4().hex[:12]}"
    try:
        with psycopg.connect(base_dsn, autocommit=True) as conn:
            conn.execute(f'CREATE SCHEMA "{schema}"')
    except psycopg.errors.InsufficientPrivilege as exc:
        pytest.skip(
            "账号没有 CREATE SCHEMA 权限；可设置 AGENT_TEST_PG_SCHEMA=public "
            f"复用已有 schema（{exc}）"
        )
    scoped = make_conninfo(base_dsn, options=f"-c search_path={schema}")
    try:
        yield scoped
    finally:
        with psycopg.connect(base_dsn, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


_CHECKPOINT_TABLES = (
    "checkpoint_migrations",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoints",
)


def _existing_checkpoint_tables(dsn: str, schema: str) -> set[str]:
    with psycopg.connect(dsn, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = %s "
            "AND tablename = ANY(%s)",
            (schema, list(_CHECKPOINT_TABLES)),
        ).fetchall()
    return {row[0] for row in rows}


def _drop_created_tables(dsn: str, schema: str, existing: set[str]) -> None:
    created = [name for name in _CHECKPOINT_TABLES if name not in existing]
    if not created:
        return
    with psycopg.connect(dsn, autocommit=True) as conn:
        for name in created:
            conn.execute(f'DROP TABLE IF EXISTS "{schema}"."{name}" CASCADE')


def _settings(tmp_path: Path, dsn: str) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="postgres",
        agent_checkpoint_dsn=dsn,
        agent_state_root=tmp_path / "state",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
    )


def _parse_sse(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


def _counts(saver, thread_id: str) -> dict[str, int]:
    with saver.conn.connection() as conn:
        return {
            table: int(
                conn.execute(
                    f"SELECT count(*) AS n FROM {table} WHERE thread_id = %s",
                    (thread_id,),
                ).fetchone()["n"]
            )
            for table in TABLES
        }


def _client(settings: Settings, saver, model):
    agent = build_agent(settings, model=model, checkpointer=saver)
    app = create_app(settings, checkpointer=saver, agent=agent)
    return api_client(app, principal="u1")


def test_roundtrip_cross_user_and_delete(tmp_path: Path, pg_dsn: str) -> None:
    """写入 → 读回 → 跨用户 404 → 删除会话后三张表都清空。"""
    settings = _settings(tmp_path, pg_dsn)
    saver = build_checkpointer(settings)
    try:
        client = _client(settings, saver, ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")]))
        thread_id = client.post("/api/sessions").json()["id"]

        with client.stream(
            "POST", "/api/chat", json={"thread_id": thread_id, "prompt": "记住：代号 demo"}
        ) as response:
            assert response.status_code == 200
            events = _parse_sse("".join(response.iter_text()))
        assert events[-1]["type"] == "done"

        history = client.get(f"/api/sessions/{thread_id}/messages").json()
        assert history["messages"][0]["content"] == "记住：代号 demo"

        # 另一个用户既读不到历史，也不能往这个 thread 提问。
        other = api_client(
            create_app(settings, checkpointer=saver, agent=build_agent(
                settings,
                model=ScriptedChatModel(script=[AIMessage(content="x", id="b1")]),
                checkpointer=saver,
            )),
            principal="u2",
        )
        assert other.get(f"/api/sessions/{thread_id}/messages").status_code == 404
        assert other.post("/api/chat", json={"thread_id": thread_id, "prompt": "x"}).status_code == 404

        before = _counts(saver, thread_id)
        assert before["checkpoints"] > 0

        assert client.delete(f"/api/sessions/{thread_id}").json() == {"removed": True}
        after = _counts(saver, thread_id)
        assert after == {table: 0 for table in TABLES}
    finally:
        saver.conn.close()


def test_prune_keep_n_leaves_no_orphans(tmp_path: Path, pg_dsn: str) -> None:
    """keep-N 脚本逻辑：保留最近 N 个，且不留下孤儿 blob/write。"""
    from scripts.dev.prune_checkpoints import _prune_keep

    settings = _settings(tmp_path, pg_dsn)
    saver = build_checkpointer(settings)
    try:
        client = _client(settings, saver, ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")]))
        thread_id = client.post("/api/sessions").json()["id"]
        for prompt in ("第一轮", "第二轮", "第三轮"):
            with client.stream(
                "POST", "/api/chat", json={"thread_id": thread_id, "prompt": prompt}
            ) as response:
                assert response.status_code == 200
                assert _parse_sse("".join(response.iter_text()))[-1]["type"] == "done"

        removed = _prune_keep(saver, thread_id, 2)
        assert removed > 0

        with saver.conn.connection() as conn:
            # 每个 namespace 最多保留 2 个 checkpoint。
            rows = conn.execute(
                "SELECT checkpoint_ns, count(*) AS n FROM checkpoints "
                "WHERE thread_id = %s GROUP BY checkpoint_ns",
                (thread_id,),
            ).fetchall()
            assert all(int(row["n"]) <= 2 for row in rows)
            # 没有孤儿 write。
            orphan_writes = conn.execute(
                "SELECT count(*) AS n FROM checkpoint_writes w "
                "LEFT JOIN checkpoints c USING (thread_id, checkpoint_ns, checkpoint_id) "
                "WHERE w.thread_id = %s AND c.checkpoint_id IS NULL",
                (thread_id,),
            ).fetchone()["n"]
            assert int(orphan_writes) == 0
            # 没有孤儿 blob。
            orphan_blobs = conn.execute(
                "SELECT count(*) AS n FROM checkpoint_blobs b "
                "WHERE b.thread_id = %s AND NOT EXISTS ("
                "  SELECT 1 FROM checkpoints c "
                "  CROSS JOIN LATERAL jsonb_each_text(c.checkpoint -> 'channel_versions') AS v "
                "  WHERE c.thread_id = b.thread_id AND c.checkpoint_ns = b.checkpoint_ns "
                "  AND v.key = b.channel AND v.value = b.version"
                ")",
                (thread_id,),
            ).fetchone()["n"]
            assert int(orphan_blobs) == 0
    finally:
        saver.conn.close()
