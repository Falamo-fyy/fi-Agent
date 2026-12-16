"""每用户 Trace 存储（SQLite）。

事实源是 ``trace_event``（append-only）；``trace_turn`` / ``trace_record`` /
``trace_part`` 是查询投影；``trace_fts`` 是 FTS5 trigram 检索索引。

所有写入由 :class:`fiagent.tracing.writer.TraceWriter` 的单线程串行执行；读取
可以来自任意 Web 线程，每次操作使用独立短连接（与 ``server/sessions.py`` 的
策略一致，避免跨线程共享连接）。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

#: FTS 单条记录最多索引的字符数，避免一条 256KB 的工具输出撑大索引。
FTS_CONTENT_CHARS = 64 * 1024
#: 检索单次最多返回条数。
MAX_SEARCH_LIMIT = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_event (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT    NOT NULL,
    turn_id     TEXT    NOT NULL,
    record_id   TEXT,
    seq         INTEGER NOT NULL,
    event_type  TEXT    NOT NULL,
    created_at  REAL    NOT NULL,
    payload     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trace_event_thread_seq
    ON trace_event(thread_id, seq, id);
CREATE INDEX IF NOT EXISTS idx_trace_event_turn
    ON trace_event(thread_id, turn_id, id);

CREATE TABLE IF NOT EXISTS trace_turn (
    thread_id    TEXT    NOT NULL,
    turn_id      TEXT    NOT NULL,
    turn_index   INTEGER NOT NULL,
    status       TEXT    NOT NULL,
    started_at   REAL    NOT NULL,
    ended_at     REAL,
    model        TEXT    NOT NULL DEFAULT '',
    user_preview TEXT    NOT NULL DEFAULT '',
    error_code   TEXT    NOT NULL DEFAULT '',
    error_message TEXT   NOT NULL DEFAULT '',
    incomplete   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (thread_id, turn_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trace_turn_index
    ON trace_turn(thread_id, turn_index);

CREATE TABLE IF NOT EXISTS trace_record (
    thread_id         TEXT    NOT NULL,
    record_id         TEXT    NOT NULL,
    turn_id           TEXT    NOT NULL,
    seq               INTEGER NOT NULL,
    kind              TEXT    NOT NULL,
    step_index        INTEGER,
    attempt           INTEGER,
    status            TEXT    NOT NULL DEFAULT 'running',
    label             TEXT    NOT NULL DEFAULT '',
    summary           TEXT    NOT NULL DEFAULT '',
    model             TEXT    NOT NULL DEFAULT '',
    tool_name         TEXT    NOT NULL DEFAULT '',
    call_id           TEXT    NOT NULL DEFAULT '',
    parent_id         TEXT    NOT NULL DEFAULT '',
    started_at        REAL,
    ended_at          REAL,
    ttft_ms           INTEGER,
    duration_ms       INTEGER,
    input_tokens      INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    output_tokens     INTEGER,
    reasoning_tokens  INTEGER,
    usage_estimated   INTEGER NOT NULL DEFAULT 0,
    finish_reason     TEXT    NOT NULL DEFAULT '',
    error_code        TEXT    NOT NULL DEFAULT '',
    error_message     TEXT    NOT NULL DEFAULT '',
    raw_ref           TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, record_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trace_record_seq
    ON trace_record(thread_id, seq);
CREATE INDEX IF NOT EXISTS idx_trace_record_turn
    ON trace_record(thread_id, turn_id, seq);

CREATE TABLE IF NOT EXISTS trace_part (
    thread_id     TEXT NOT NULL,
    record_id     TEXT NOT NULL,
    part          TEXT NOT NULL,
    content       TEXT NOT NULL,
    content_type  TEXT NOT NULL DEFAULT 'text/plain',
    original_bytes INTEGER NOT NULL,
    truncated     INTEGER NOT NULL DEFAULT 0,
    sha256        TEXT NOT NULL,
    PRIMARY KEY (thread_id, record_id, part)
);
CREATE INDEX IF NOT EXISTS idx_trace_part_record
    ON trace_part(thread_id, record_id);

CREATE TABLE IF NOT EXISTS trace_meta (
    thread_id   TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (thread_id, key)
);

CREATE VIRTUAL TABLE IF NOT EXISTS trace_fts USING fts5(
    thread_id UNINDEXED,
    record_id UNINDEXED,
    turn_id UNINDEXED,
    content,
    tokenize='trigram'
);
"""

_RECORD_COLUMNS = (
    "thread_id",
    "record_id",
    "turn_id",
    "seq",
    "kind",
    "step_index",
    "attempt",
    "status",
    "label",
    "summary",
    "model",
    "tool_name",
    "call_id",
    "parent_id",
    "started_at",
    "ended_at",
    "ttft_ms",
    "duration_ms",
    "input_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "usage_estimated",
    "finish_reason",
    "error_code",
    "error_message",
    "raw_ref",
)

_TURN_COLUMNS = (
    "thread_id",
    "turn_id",
    "turn_index",
    "status",
    "started_at",
    "ended_at",
    "model",
    "user_preview",
    "error_code",
    "error_message",
    "incomplete",
)

_INIT_LOCK = threading.Lock()
_READY: set[str] = set()


class TraceStore:
    """单个 ``traces.db`` 的读写封装。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._initialize()

    # ------------------------------------------------------------------ 连接
    def _initialize(self) -> None:
        key = str(self.path)
        with _INIT_LOCK:
            if key in _READY and self.path.exists():
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout=5000")
                conn.executescript(_SCHEMA)
            finally:
                conn.close()
            _READY.add(key)

    def connect(self) -> sqlite3.Connection:
        """打开短连接；调用方负责关闭。"""
        conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    # ------------------------------------------------------------------ 写入
    def upsert_turn(self, data: dict[str, Any]) -> None:
        conn = self.connect()
        try:
            existing = conn.execute(
                "SELECT * FROM trace_turn WHERE thread_id=? AND turn_id=?",
                (data["thread_id"], data["turn_id"]),
            ).fetchone()
            merged = dict(existing) if existing is not None else {
                "thread_id": data["thread_id"],
                "turn_id": data["turn_id"],
                "turn_index": data["turn_index"],
                "status": "running",
                "started_at": data.get("started_at", time.time()),
                "ended_at": None,
                "model": "",
                "user_preview": "",
                "error_code": "",
                "error_message": "",
                "incomplete": 0,
            }
            for key, value in data.items():
                if key == "clear_ended_at":
                    continue
                if value is not None:
                    merged[key] = value
            if data.get("clear_ended_at"):
                merged["ended_at"] = None
            columns = ", ".join(_TURN_COLUMNS)
            placeholders = ", ".join("?" for _ in _TURN_COLUMNS)
            values = [merged.get(column) for column in _TURN_COLUMNS]
            conn.execute(
                f"INSERT OR REPLACE INTO trace_turn ({columns}) VALUES ({placeholders})",
                values,
            )
        finally:
            conn.close()

    def next_turn_index(self, thread_id: str) -> int:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) AS n FROM trace_turn WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
            return int(row["n"]) + 1
        finally:
            conn.close()

    def latest_waiting_turn(self, thread_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM trace_turn WHERE thread_id=? AND status='waiting' "
                "ORDER BY turn_index DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def upsert_record(self, data: dict[str, Any]) -> int:
        """插入或合并一条记录，返回它稳定的 ``seq``。"""
        conn = self.connect()
        try:
            existing = conn.execute(
                "SELECT * FROM trace_record WHERE thread_id=? AND record_id=?",
                (data["thread_id"], data["record_id"]),
            ).fetchone()
            if existing is None:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS n FROM trace_record WHERE thread_id=?",
                    (data["thread_id"],),
                ).fetchone()
                merged = {column: None for column in _RECORD_COLUMNS}
                merged.update(
                    {
                        "thread_id": data["thread_id"],
                        "record_id": data["record_id"],
                        "turn_id": data["turn_id"],
                        "seq": int(row["n"]) + 1,
                        "status": "running",
                        "label": "",
                        "summary": "",
                        "model": "",
                        "tool_name": "",
                        "call_id": "",
                        "parent_id": "",
                        "usage_estimated": 0,
                        "finish_reason": "",
                        "error_code": "",
                        "error_message": "",
                        "raw_ref": "",
                    }
                )
            else:
                merged = dict(existing)
            for key, value in data.items():
                if value is not None:
                    merged[key] = value
            columns = ", ".join(_RECORD_COLUMNS)
            placeholders = ", ".join("?" for _ in _RECORD_COLUMNS)
            update_columns = [column for column in _RECORD_COLUMNS if column not in {"thread_id", "record_id"}]
            update_clause = ", ".join(f"{column}=excluded.{column}" for column in update_columns)
            values = [merged.get(column) for column in _RECORD_COLUMNS]
            # 用 UPSERT 原地更新，保留 rowid，跨会话检索的 rowid 游标才保持稳定。
            conn.execute(
                f"INSERT INTO trace_record ({columns}) VALUES ({placeholders}) "
                f"ON CONFLICT(thread_id, record_id) DO UPDATE SET {update_clause}",
                values,
            )
            self._rebuild_fts(conn, data["thread_id"], data["record_id"])
            return int(merged["seq"])
        finally:
            conn.close()

    def upsert_part(
        self,
        *,
        thread_id: str,
        record_id: str,
        part: str,
        content: str,
        content_type: str,
        original_bytes: int,
        truncated: bool,
        sha256: str,
    ) -> None:
        conn = self.connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO trace_part "
                "(thread_id, record_id, part, content, content_type, original_bytes, truncated, sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    thread_id,
                    record_id,
                    part,
                    content,
                    content_type,
                    original_bytes,
                    1 if truncated else 0,
                    sha256,
                ),
            )
            self._rebuild_fts(conn, thread_id, record_id)
        finally:
            conn.close()

    def append_event(
        self,
        *,
        thread_id: str,
        turn_id: str,
        record_id: str | None,
        seq: int,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        conn = self.connect()
        try:
            conn.execute(
                "INSERT INTO trace_event "
                "(thread_id, turn_id, record_id, seq, event_type, created_at, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    thread_id,
                    turn_id,
                    record_id,
                    seq,
                    event_type,
                    time.time(),
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )
        finally:
            conn.close()

    def _rebuild_fts(self, conn: sqlite3.Connection, thread_id: str, record_id: str) -> None:
        """重建单条记录的 FTS 行：summary + 各 part 前 64KB。"""
        row = conn.execute(
            "SELECT summary FROM trace_record WHERE thread_id=? AND record_id=?",
            (thread_id, record_id),
        ).fetchone()
        if row is None:
            return
        chunks = [str(row["summary"] or "")]
        remaining = FTS_CONTENT_CHARS - len(chunks[0])
        if remaining > 0:
            for part_row in conn.execute(
                "SELECT content FROM trace_part WHERE thread_id=? AND record_id=? ORDER BY part",
                (thread_id, record_id),
            ):
                content = str(part_row["content"] or "")
                if not content:
                    continue
                take = content[:remaining]
                chunks.append(take)
                remaining -= len(take)
                if remaining <= 0:
                    break
        content = "\n".join(chunks)
        conn.execute(
            "DELETE FROM trace_fts WHERE thread_id=? AND record_id=?",
            (thread_id, record_id),
        )
        conn.execute(
            "INSERT INTO trace_fts (thread_id, record_id, turn_id, content) "
            "SELECT thread_id, record_id, turn_id, ? FROM trace_record "
            "WHERE thread_id=? AND record_id=?",
            (content, thread_id, record_id),
        )

    def set_meta(self, thread_id: str, key: str, value: str) -> None:
        conn = self.connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO trace_meta (thread_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, key, value, time.time()),
            )
        finally:
            conn.close()

    def get_meta(self, thread_id: str, key: str) -> str | None:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT value FROM trace_meta WHERE thread_id=? AND key=?",
                (thread_id, key),
            ).fetchone()
            return str(row["value"]) if row is not None else None
        finally:
            conn.close()

    def mark_incomplete(self, thread_id: str, turn_id: str) -> None:
        conn = self.connect()
        try:
            conn.execute(
                "UPDATE trace_turn SET incomplete=1 WHERE thread_id=? AND turn_id=?",
                (thread_id, turn_id),
            )
        finally:
            conn.close()

    def delete_thread(self, thread_id: str) -> None:
        """删除某会话的全部 trace（会话删除/裁剪/保留期清理时调用）。"""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM trace_fts WHERE thread_id=?", (thread_id,))
                for table in ("trace_part", "trace_record", "trace_turn", "trace_event", "trace_meta"):
                    conn.execute(f"DELETE FROM {table} WHERE thread_id=?", (thread_id,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    # ------------------------------------------------------------------ 读取
    def list_turns(self, thread_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM trace_turn WHERE thread_id=? ORDER BY turn_index DESC LIMIT ?",
                (thread_id, limit),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]
        finally:
            conn.close()

    def get_records(
        self,
        thread_id: str,
        *,
        before_seq: int | None,
        after_seq: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if after_seq is not None:
                rows = conn.execute(
                    "SELECT * FROM trace_record WHERE thread_id=? AND seq>? ORDER BY seq ASC LIMIT ?",
                    (thread_id, after_seq, limit),
                ).fetchall()
                return [dict(row) for row in rows]
            if before_seq is not None:
                rows = conn.execute(
                    "SELECT * FROM trace_record WHERE thread_id=? AND seq<? ORDER BY seq DESC LIMIT ?",
                    (thread_id, before_seq, limit),
                ).fetchall()
                return [dict(row) for row in reversed(rows)]
            rows = conn.execute(
                "SELECT * FROM trace_record WHERE thread_id=? ORDER BY seq DESC LIMIT ?",
                (thread_id, limit),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]
        finally:
            conn.close()

    def has_records_before(self, thread_id: str, seq: int) -> bool:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM trace_record WHERE thread_id=? AND seq<? LIMIT 1",
                (thread_id, seq),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def max_step(self, thread_id: str, turn_id: str) -> int:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(step_index), 0) AS n FROM trace_record "
                "WHERE thread_id=? AND turn_id=?",
                (thread_id, turn_id),
            ).fetchone()
            return int(row["n"] or 0)
        finally:
            conn.close()

    def max_seq(self, thread_id: str) -> int:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS n FROM trace_record WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
            return int(row["n"])
        finally:
            conn.close()

    def get_record(self, thread_id: str, record_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM trace_record WHERE thread_id=? AND record_id=?",
                (thread_id, record_id),
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["parts"] = [
                dict(part)
                for part in conn.execute(
                    "SELECT part, content_type, original_bytes, truncated, sha256, "
                    "length(content) AS chars FROM trace_part "
                    "WHERE thread_id=? AND record_id=? ORDER BY part",
                    (thread_id, record_id),
                ).fetchall()
            ]
            return result
        finally:
            conn.close()

    def get_part(self, thread_id: str, record_id: str, part: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM trace_part WHERE thread_id=? AND record_id=? AND part=?",
                (thread_id, record_id, part),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    # ------------------------------------------------------------------ 检索
    @staticmethod
    def tokenize(query: str) -> list[str]:
        return [token for token in (query or "").strip().split() if token]

    def _hit_ids(
        self,
        conn: sqlite3.Connection,
        tokens: list[str],
        limit: int,
        *,
        thread_id: str | None = None,
    ) -> list[tuple[str, str]]:
        """返回命中的 ``(thread_id, record_id)``；FTS 与短词 LIKE 统一处理。"""
        if not tokens:
            return []
        suffix = " AND thread_id=?" if thread_id else ""
        if all(len(token) >= 3 for token in tokens):
            match = " AND ".join('"' + token.replace('"', '""') + '"' for token in tokens)
            params: list[Any] = [match]
            if thread_id:
                params.append(thread_id)
            params.append(limit)
            rows = conn.execute(
                f"SELECT thread_id, record_id FROM trace_fts WHERE trace_fts MATCH ?{suffix} LIMIT ?",
                params,
            ).fetchall()
            return [(str(row[0]), str(row[1])) for row in rows]

        clauses = " AND ".join("lower(content) LIKE ? ESCAPE '\\'" for _ in tokens)
        params = [f"%{_escape_like(token.lower())}%" for token in tokens]
        if thread_id:
            params.append(thread_id)
        params.append(limit)
        rows = conn.execute(
            f"SELECT thread_id, record_id FROM trace_fts WHERE {clauses}{suffix} LIMIT ?",
            params,
        ).fetchall()
        return [(str(row[0]), str(row[1])) for row in rows]

    def search_thread(self, thread_id: str, query: str, *, limit: int = 200) -> list[str]:
        tokens = self.tokenize(query)
        if not tokens:
            return []
        conn = self.connect()
        try:
            hits = self._hit_ids(conn, tokens, MAX_SEARCH_LIMIT, thread_id=thread_id)
            ids = [record_id for _hit_thread, record_id in hits]
            if not ids:
                return []
            placeholders = ", ".join("?" for _ in ids)
            rows = conn.execute(
                f"SELECT record_id FROM trace_record WHERE thread_id=? AND record_id IN ({placeholders}) "
                "ORDER BY seq",
                (thread_id, *ids),
            ).fetchall()
            return [str(row[0]) for row in rows][:limit]
        finally:
            conn.close()


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def delete_thread_traces(path: Path, thread_id: str) -> bool:
    """删除指定 traces.db 中某会话的全部数据；库不存在时返回 ``False``。

    会话删除/保留期清理统一走这里，避免调用方各自构造 ``TraceStore`` 并
    重复实现存在性判断。
    """
    if not path.exists():
        return False
    TraceStore(path).delete_thread(thread_id)
    return True
