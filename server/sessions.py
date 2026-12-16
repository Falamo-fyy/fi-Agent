"""Web 会话注册表：thread_id → {标题, 创建/更新时间}。

职责边界：checkpoint（SQLite）负责"消息与图状态"的持久化；会话列表
（标题、排序、删除）由本模块维护，两者以 ``thread_id`` 关联。
会话使用的模型标识与 principal 也存于本库（``session_model`` 表），
使进程重启后的审批恢复仍能选回同一个 Agent 实例。

**为什么不是 JSON**：JSON 注册表每次写入都要整表重写，两个标签页同时重命名
会互相覆盖，进程崩溃还可能留下半截文件。SQLite 用事务解决并发与原子性，
按标题检索、分页等都可以后加；代价只是一次 ``sqlite3`` 打开。

**兼容旧路径**：调用方可能仍传 ``.../sessions.json``（历史接口与测试如此），
本模块会自动把库落在同目录的 ``sessions.db``，并在首次访问时把旧 JSON
导入后改名为 ``.migrated.bak``。库文件才是唯一事实来源。

全部函数都是**与 Web 框架无关的纯存储逻辑**，可脱离 FastAPI 单测。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_TITLE = "新会话"

#: 库文件名；与 checkpoints.sqlite 并列，便于"删用户 = 删目录"。
DB_NAME = "sessions.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS session (
    thread_id  TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    deleted_at REAL
);
CREATE INDEX IF NOT EXISTS idx_session_list
    ON session(deleted_at, updated_at DESC);
CREATE TABLE IF NOT EXISTS session_model (
    thread_id  TEXT PRIMARY KEY,
    model_id   TEXT NOT NULL,
    principal  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turn_stats (
    thread_id         TEXT    NOT NULL,
    message_id        TEXT    NOT NULL,
    created_at        REAL    NOT NULL,
    model             TEXT    NOT NULL,
    output_tokens     INTEGER NOT NULL,
    estimated         INTEGER NOT NULL,
    first_token_ms    INTEGER NOT NULL,
    generation_ms     INTEGER NOT NULL,
    tokens_per_second REAL    NOT NULL,
    PRIMARY KEY (thread_id, message_id)
);
"""


def _db_path(path: Path) -> Path:
    """把调用方传入的路径归一化成库文件路径。

    传 ``sessions.json``（旧契约）时落到同目录 ``sessions.db``；传其它后缀
    （测试可直接给 ``.db``）时原样使用。
    """
    if path.suffix in {"", ".json"}:
        return path.with_name(DB_NAME)
    return path


#: 首次建库（切换 journal_mode / 建表 / 导入 JSON）会短暂持有排它锁。
#: 同一进程内用一把锁串行化初始化，避免多线程同时首次打开时互相撞上
#: ``database is locked``；跨进程仍由 ``busy_timeout`` 兜底。
_INIT_LOCK = threading.Lock()

#: 已完成初始化的库路径（进程内）。初始化只需一次，之后每次调用直接建连接。
_READY: set[str] = set()


def _initialize(legacy: Path, db: Path) -> None:
    """建库、建表、导入旧 JSON；同一路径在同一进程内只执行一次。

    **不使用 WAL**：本模块每次调用都新建连接（用完即关），而 WAL 连接需要
    创建并维护 ``-shm`` 共享内存文件；短连接频繁创建/销毁时，部分连接会因
    拿不到 WAL 索引而降级为只读，写入随即报 ``attempt to write a readonly
    database``。实测（Windows，8 线程 × 40 次写入）：WAL 模式下 10/10 轮复现，
    默认回滚日志模式 0/10 轮；并发度降到 2 也仍复现。注册表每用户只有一张
    小表、并发写入很低，回滚日志配合 ``busy_timeout`` 足够。
    """
    with _INIT_LOCK:
        key = str(db)
        if key in _READY and db.exists():
            return
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db), timeout=10.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            # 并发写排队等待，而不是立刻抛 database is locked。
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(_SCHEMA)
            _migrate_json(conn, legacy)
        except BaseException:
            conn.close()
            raise
        conn.close()
        _READY.add(key)


def _connect(path: Path) -> sqlite3.Connection:
    """打开（并按需初始化）注册表库。"""
    db = _db_path(path)
    # 库文件在进程运行期间被外部删除时，_READY 会给出过期结论；多一次
    # exists() 判断即可回到重新初始化的分支。
    if str(db) not in _READY or not db.exists():
        _initialize(path, db)
    conn = sqlite3.connect(str(db), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


@contextmanager
def _open(path: Path) -> Any:
    """连接的上下文管理器：``sqlite3.Connection`` 自身不负责关闭，必须显式关。"""
    conn = _connect(path)
    try:
        yield conn
    finally:
        conn.close()


def _migrate_json(conn: sqlite3.Connection, path: Path) -> None:
    """把旧 ``sessions.json`` 一次性导入库，并把源文件改名。

    只在库为空时导入，重复执行不会覆盖已有数据；JSON 损坏时按空表处理，
    但仍然改名，避免每次请求都重复解析同一个坏文件。
    """
    if path.suffix != ".json" or not path.exists():
        return
    if conn.execute("SELECT COUNT(*) FROM session").fetchone()[0] > 0:
        return

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        records = raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        records = {}

    rows: list[tuple[str, str, float, float]] = []
    for thread_id, entry in records.items():
        if not isinstance(entry, dict):
            continue
        now = _now()
        rows.append(
            (
                str(thread_id),
                str(entry.get("title") or DEFAULT_TITLE),
                float(entry.get("created_at") or now),
                float(entry.get("updated_at") or now),
            )
        )
    if rows:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO session(thread_id,title,created_at,updated_at) "
                "VALUES(?,?,?,?)",
                rows,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    target = path.with_name(path.name + ".migrated.bak")
    try:
        if target.exists():
            target = path.with_name(f"{path.name}.migrated.{int(time.time())}.bak")
        path.replace(target)
    except OSError:
        # 改名失败不影响数据已经入库；下次启动会再次执行一次幂等导入。
        pass


def _entry(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["thread_id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _now() -> float:
    return time.time()


def _next_timestamp(conn: sqlite3.Connection, now: float) -> float:
    """返回严格大于库内所有 ``updated_at`` 的刷新时间戳。

    Windows 的 ``time.time()`` 精度约 15ms：同一时钟周期内「新建会话 → 立刻提问」
    会让两条记录的 ``updated_at`` 相等，列表只能按插入顺序排，刚提问的旧会话
    因此没有置顶。这里在必要时把时间推进一个最小步长，保证「最近更新」的
    先后关系确定（推进量远小于时钟精度，不影响展示）。
    """
    latest = conn.execute("SELECT MAX(updated_at) FROM session").fetchone()[0]
    return max(now, float(latest or 0.0) + 1e-6)


def list_sessions(path: Path) -> list[dict[str, Any]]:
    """按最近更新时间倒序返回会话列表。

    时间戳相同时按插入顺序倒序（``rowid DESC``）稳定排列。
    """
    with _open(path) as conn:
        rows = conn.execute(
            "SELECT thread_id, title, created_at, updated_at FROM session "
            "WHERE deleted_at IS NULL ORDER BY updated_at DESC, rowid DESC"
        ).fetchall()
    return [_entry(row) for row in rows]


def get_session(path: Path, thread_id: str) -> dict[str, Any] | None:
    """取单个会话信息；不存在（或已删除）返回 ``None``。"""
    with _open(path) as conn:
        row = conn.execute(
            "SELECT thread_id, title, created_at, updated_at FROM session "
            "WHERE thread_id = ? AND deleted_at IS NULL",
            (thread_id,),
        ).fetchone()
    return _entry(row) if row is not None else None


def create_session(
    path: Path, *, thread_id: str | None = None, title: str = DEFAULT_TITLE
) -> dict[str, Any]:
    """新建会话记录；``thread_id`` 缺省时生成短随机 ID。

    显式传入已存在的 ``thread_id`` 时按"创建/重置"处理：标题与更新时间覆盖，
    ``created_at`` 保留最早一次。
    """
    tid = thread_id or uuid.uuid4().hex[:12]
    now = _now()
    with _open(path) as conn:
        conn.execute(
            "INSERT INTO session(thread_id,title,created_at,updated_at,deleted_at) "
            "VALUES(?,?,?,?,NULL) "
            "ON CONFLICT(thread_id) DO UPDATE SET "
            "title = excluded.title, updated_at = excluded.updated_at, deleted_at = NULL",
            (tid, title or DEFAULT_TITLE, now, now),
        )
        row = conn.execute(
            "SELECT thread_id, title, created_at, updated_at FROM session WHERE thread_id = ?",
            (tid,),
        ).fetchone()
    return _entry(row)


def touch_session(path: Path, thread_id: str, *, first_prompt: str | None = None) -> dict[str, Any]:
    """刷新会话的更新时间；首次对话时用首条提问作为会话标题。"""
    now = _now()
    with _open(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT thread_id, title, created_at, updated_at FROM session "
                "WHERE thread_id = ? AND deleted_at IS NULL",
                (thread_id,),
            ).fetchone()
            if row is None:
                # 历史会话可能在迁移前就存在；这里补一条，避免对话成功但列表里没有。
                created = now
                title = DEFAULT_TITLE
            else:
                created = float(row["created_at"])
                title = str(row["title"])

            updated = _next_timestamp(conn, now)
            if first_prompt and title == DEFAULT_TITLE:
                text = " ".join(first_prompt.split())
                title = text[:24] + ("…" if len(text) > 24 else "")
            conn.execute(
                "INSERT INTO session(thread_id,title,created_at,updated_at,deleted_at) "
                "VALUES(?,?,?,?,NULL) "
                "ON CONFLICT(thread_id) DO UPDATE SET "
                "title = excluded.title, updated_at = excluded.updated_at, deleted_at = NULL",
                (thread_id, title or DEFAULT_TITLE, created, updated),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return {
        "id": thread_id,
        "title": title or DEFAULT_TITLE,
        "created_at": created,
        "updated_at": updated,
    }


def rename_session(path: Path, thread_id: str, title: str) -> dict[str, Any] | None:
    """重命名会话；会话不存在返回 ``None``。"""
    clean = title.strip() or DEFAULT_TITLE
    with _open(path) as conn:
        cursor = conn.execute(
            "UPDATE session SET title = ? WHERE thread_id = ? AND deleted_at IS NULL",
            (clean, thread_id),
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT thread_id, title, created_at, updated_at FROM session WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    return _entry(row)


def remove_session(path: Path, thread_id: str) -> bool:
    """删除会话记录及其模型映射；返回是否真的删了会话。

    两条 DELETE 放在同一事务：注册表删了但映射仍在时，新建的同名 thread 会
    读到上一次的模型选择。
    """
    with _open(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            cursor = conn.execute("DELETE FROM session WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM session_model WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM turn_stats WHERE thread_id = ?", (thread_id,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return cursor.rowcount > 0


def set_session_model(path: Path, thread_id: str, model_id: str, principal: str) -> None:
    """写入（或覆盖）会话使用的模型与 principal。"""
    with _open(path) as conn:
        conn.execute(
            "INSERT INTO session_model(thread_id, model_id, principal) VALUES(?,?,?) "
            "ON CONFLICT(thread_id) DO UPDATE SET "
            "model_id = excluded.model_id, principal = excluded.principal",
            (thread_id, model_id, principal),
        )


def get_session_model(path: Path, thread_id: str) -> dict[str, str] | None:
    """读取会话模型映射；不存在时返回 ``None``。"""
    with _open(path) as conn:
        row = conn.execute(
            "SELECT model_id, principal FROM session_model WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    if row is None:
        return None
    return {"model_id": str(row["model_id"]), "principal": str(row["principal"])}


def remove_session_model(path: Path, thread_id: str) -> None:
    """删除会话模型映射（注册表删除时已级联，供调用方单独清理）。"""
    with _open(path) as conn:
        conn.execute("DELETE FROM session_model WHERE thread_id = ?", (thread_id,))


def count_sessions(path: Path) -> int:
    """返回活跃（未删除）会话条数。"""
    with _open(path) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM session WHERE deleted_at IS NULL"
            ).fetchone()[0]
        )


def prune_to_limit(path: Path, limit: int, *, preserve: set[str] | None = None) -> list[str]:
    """把活跃会话数裁剪到 ``limit`` 以内，返回被删除的会话标识。

    删除顺序与列表排序同源：``updated_at`` 升序（最早更新的先删），同一时间戳
    按 ``rowid`` 升序。``limit <= 0`` 视为不裁剪并返回空列表——"0 表示不限制"
    的语义由调用方解释，本函数不接受"删光"这种解释。

    Args:
        path: 会话注册表路径（按用户隔离）。
        limit: 保留的最大会话数；非正数时不做任何操作。
        preserve: 不得删除的会话标识（刚创建的会话、本进程内仍有轮次在跑的会话）。
            被跳过的会话不占删除名额，删除会顺延到下一个最早的会话；只有在候选
            会话全部被保护时，结果才会高于 ``limit``。

    两条 DELETE（``session`` / ``session_model``）在同一事务内完成：注册表删了
    而模型映射仍在时，将来同名 thread 会读到上一次的模型选择。
    """
    if limit <= 0:
        return []
    keep = {str(item) for item in (preserve or ())}
    victims: list[str] = []
    with _open(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            rows = conn.execute(
                "SELECT thread_id FROM session WHERE deleted_at IS NULL "
                "ORDER BY updated_at ASC, rowid ASC"
            ).fetchall()
            excess = len(rows) - limit
            for row in rows:
                if excess <= 0:
                    break
                thread_id = str(row["thread_id"])
                if thread_id in keep:
                    continue
                victims.append(thread_id)
                excess -= 1
            if victims:
                marks = ",".join("?" * len(victims))
                conn.execute(f"DELETE FROM session WHERE thread_id IN ({marks})", victims)
                conn.execute(
                    f"DELETE FROM session_model WHERE thread_id IN ({marks})", victims
                )
                conn.execute(
                    f"DELETE FROM turn_stats WHERE thread_id IN ({marks})", victims
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return victims


def expired_thread_ids(path: Path, cutoff: float) -> list[str]:
    """返回最后更新时间早于 ``cutoff`` 的会话标识（保留期清理用）。"""
    with _open(path) as conn:
        rows = conn.execute(
            "SELECT thread_id FROM session "
            "WHERE deleted_at IS NULL AND updated_at < ? ORDER BY updated_at ASC",
            (cutoff,),
        ).fetchall()
    return [str(row["thread_id"]) for row in rows]


def save_turn_stats(path: Path, thread_id: str, stats: dict[str, Any]) -> None:
    """写入一轮的模型与输出性能（按消息 id 唯一，重复写入覆盖）。

    ``message_id`` 为空时直接跳过：没有稳定的消息锚点就无法在历史恢复时对号入座，
    存下来只会是一条永远匹配不到的记录。
    """
    message_id = str(stats.get("message_id") or "")
    if not message_id:
        return
    with _open(path) as conn:
        conn.execute(
            "INSERT INTO turn_stats(thread_id,message_id,created_at,model,output_tokens,"
            "estimated,first_token_ms,generation_ms,tokens_per_second) "
            "VALUES(?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(thread_id,message_id) DO UPDATE SET "
            "model = excluded.model, output_tokens = excluded.output_tokens, "
            "estimated = excluded.estimated, first_token_ms = excluded.first_token_ms, "
            "generation_ms = excluded.generation_ms, "
            "tokens_per_second = excluded.tokens_per_second",
            (
                thread_id,
                message_id,
                _now(),
                str(stats.get("model") or ""),
                int(stats.get("output_tokens") or 0),
                1 if stats.get("estimated") else 0,
                int(stats.get("first_token_ms") or 0),
                int(stats.get("generation_ms") or 0),
                float(stats.get("tokens_per_second") or 0.0),
            ),
        )


def turn_stats_by_message(path: Path, thread_id: str) -> dict[str, dict[str, Any]]:
    """该会话每轮输出性能，按消息 id 索引（历史恢复时回填到对应气泡）。"""
    with _open(path) as conn:
        rows = conn.execute(
            "SELECT message_id, model, output_tokens, estimated, first_token_ms, "
            "generation_ms, tokens_per_second FROM turn_stats WHERE thread_id = ?",
            (thread_id,),
        ).fetchall()
    return {
        str(row["message_id"]): {
            "message_id": str(row["message_id"]),
            "model": str(row["model"]),
            "output_tokens": int(row["output_tokens"]),
            "estimated": bool(row["estimated"]),
            "first_token_ms": int(row["first_token_ms"]),
            "generation_ms": int(row["generation_ms"]),
            "tokens_per_second": float(row["tokens_per_second"]),
        }
        for row in rows
    }
