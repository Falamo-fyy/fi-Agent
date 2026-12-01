"""手动清理 PostgreSQL checkpointer（``CHECKPOINTER_TYPE=postgres``）。

用法::

    # 保留每个 thread 最近 1 个 checkpoint（LangGraph 官方 keep_latest）
    uv run python scripts/dev/prune_checkpoints.py --all --keep 1

    # 只清理指定 thread，保留最近 5 个 checkpoint
    uv run python scripts/dev/prune_checkpoints.py --thread u1-a1b2c3d4 --keep 5

    # 删除指定 thread 的全部 checkpoint（含 blobs / writes）
    uv run python scripts/dev/prune_checkpoints.py --thread u1-a1b2c3d4 --keep 0

设计说明：

* ``keep=0`` 走 ``PostgresSaver.prune(strategy="delete")``，一个事务删净
  ``checkpoints`` / ``checkpoint_blobs`` / ``checkpoint_writes``；
* ``keep=1`` 走 ``prune(strategy="keep_latest")``，保留 LangGraph 认为的“最新”
  checkpoint（含子图 namespace 的处理）；
* ``keep>1`` 没有官方 API，这里复用同一套 SQL 语义，按 ``checkpoint_ns`` 保留
  最近 N 个，并同步清理不再被引用的 blob 与对应 writes。不会只删 checkpoints
  行而留下孤儿。
* 使用 ``AGENT_CHECKPOINT_DSN``（或 ``--dsn`` 覆盖）。脚本**不调用**
  ``setup()``：它会先做版本校验，而校验必须发生在任何写入之前。
* **版本身份校验**：手写 SQL 依赖 LangGraph 的私有表结构与内部 metadata 键，
  升级上游后可能删错数据。脚本启动时读 ``checkpoint_migrations`` 的最大版本，
  与本机 ``PostgresSaver.MIGRATIONS`` 的版本不一致就拒绝运行（退出码 3），
  不做任何写入。表未初始化（如全新库）同样按不一致处理——它本来也没有可清理
  的内容。
* ``--all`` 按 ``thread_id`` keyset 分页（``--page-size``，默认 200），不会
  一次性把全库 thread 拉进内存。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

from pydantic import SecretStr

from fiagent.config import Settings, get_settings
from fiagent.orchestration.runtime import CheckpointerConfigError, build_checkpointer

#: ``--all`` 每页拉取的 thread 数。一次性拉全库在会话量大时会把内存与游标压满。
DEFAULT_PAGE_SIZE = 200

#: 按 namespace 保留最近 N 个 checkpoint。checkpoint_id 是时间有序的 UUID，
#: 与 LangGraph 官方 prune 的 ``ORDER BY checkpoint_id DESC`` 保持一致。
_KEEP_N_SQL = """
SELECT checkpoint_ns, checkpoint_id
FROM (
    SELECT checkpoint_ns, checkpoint_id,
           row_number() OVER (
               PARTITION BY checkpoint_ns ORDER BY checkpoint_id DESC
           ) AS rn
    FROM checkpoints
    WHERE thread_id = %s
) ranked
WHERE rn <= %s
"""

#: 官方 prune 的 DeltaChannel 保护：这类线程不能用“只留最新 N 个”的方式裁剪，
#: 否则最新 checkpoint 依赖的祖先链被删，重建出来的 channel 会是空值。
_DELTA_SQL = """
SELECT thread_id FROM checkpoints
WHERE thread_id = %s AND (
    metadata ? 'counters_since_delta_snapshot'
    OR metadata ? 'delta_writes_versioned'
)
UNION
SELECT c.thread_id
FROM checkpoints c
CROSS JOIN LATERAL jsonb_each(c.checkpoint -> 'channel_values') AS v
CROSS JOIN LATERAL (
    SELECT 1 FROM checkpoint_blobs b
    WHERE b.thread_id = c.thread_id
    AND b.checkpoint_ns = c.checkpoint_ns
    AND b.channel = v.key
    AND b.version = c.checkpoint -> 'channel_versions' ->> v.key
    LIMIT 1
) AS snapshot
WHERE c.thread_id = %s AND v.value = 'true'::jsonb
LIMIT 1
"""

_DELETE_WRITES_SQL = """
DELETE FROM checkpoint_writes
WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id <> ALL(%s)
"""

_DELETE_CHECKPOINTS_SQL = """
WITH deleted AS (
    DELETE FROM checkpoints
    WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id <> ALL(%s)
    RETURNING checkpoint -> 'channel_versions' AS versions
)
SELECT DISTINCT v.key AS channel, v.value AS version
FROM deleted
CROSS JOIN LATERAL jsonb_each_text(deleted.versions) AS v
"""

_CLEAR_PARENT_SQL = """
UPDATE checkpoints SET parent_checkpoint_id = NULL
WHERE thread_id = %s AND checkpoint_ns = %s
AND checkpoint_id = ANY(%s) AND parent_checkpoint_id <> ALL(%s)
"""

_REFERENCED_BLOBS_SQL = """
SELECT DISTINCT v.key AS channel, v.value AS version
FROM checkpoints c
CROSS JOIN LATERAL jsonb_each_text(c.checkpoint -> 'channel_versions') AS v
WHERE c.thread_id = %s AND c.checkpoint_ns = %s
"""

_DELETE_BLOBS_SQL = """
DELETE FROM checkpoint_blobs
WHERE thread_id = %s AND checkpoint_ns = %s AND channel = %s AND version = ANY(%s)
"""


class PruneRefused(RuntimeError):
    """库的 schema 版本与本机 LangGraph 不一致，拒绝清理。"""


def _expected_version(saver: Any) -> int:
    """本机 ``PostgresSaver`` 支持的最高迁移版本（``MIGRATIONS`` 的下标）。"""
    migrations = getattr(saver, "MIGRATIONS", None)
    if not migrations:
        raise PruneRefused("当前 LangGraph 版本没有暴露 MIGRATIONS，无法校验表结构版本")
    return len(migrations) - 1


def _schema_version(saver: Any) -> int:
    """库里已应用的最高迁移版本；表不存在或为空时视为 ``-1``。"""
    with saver.conn.connection() as conn:
        exists = conn.execute(
            "SELECT to_regclass('checkpoint_migrations') IS NOT NULL AS ok"
        ).fetchone()["ok"]
        if not exists:
            return -1
        row = conn.execute(
            "SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1"
        ).fetchone()
    return -1 if row is None else int(row["v"])


def _assert_schema_matches(saver: Any) -> int:
    """校验库版本与本机库版本一致；不一致抛 :class:`PruneRefused`。"""
    expected = _expected_version(saver)
    actual = _schema_version(saver)
    if actual != expected:
        raise PruneRefused(
            f"checkpoint 表版本是 {actual}，本机 LangGraph 期望 {expected}。"
            "手写 SQL 依赖具体表结构，版本不一致可能删错数据。"
            "请改用与库同版本的 langgraph 运行本脚本；"
            "库落后时先用该版本的 PostgresSaver.setup() 完成迁移再清理。"
        )
    return actual


def _thread_batches(saver: Any, batch_size: int) -> Iterator[list[str]]:
    """按 ``thread_id`` 升序分页产出 thread（keyset 分页，不一次性拉全库）。"""
    last = ""
    while True:
        with saver.conn.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints "
                "WHERE thread_id > %s ORDER BY thread_id LIMIT %s",
                (last, batch_size),
            ).fetchall()
        ids = [str(row["thread_id"]) for row in rows]
        if not ids:
            return
        yield ids
        last = ids[-1]


def _prune_keep(saver: Any, thread_id: str, keep: int) -> int:
    """按 namespace 保留最近 ``keep`` 个 checkpoint，返回删除的 checkpoint 数。

    只用于 ``keep > 1``；``keep=0/1`` 走官方 ``prune``。调用前
    :func:`_assert_schema_matches` 已确认表结构与本机版本一致。
    """
    deleted = 0
    with saver.conn.connection() as conn:
        with conn.transaction():
            # 与官方 prune 一致：整个 thread 用同一快照，避免清理期间新写入被误删。
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            if conn.execute(_DELTA_SQL, (thread_id, thread_id)).fetchone():
                raise RuntimeError(
                    f"thread {thread_id} 使用 DeltaChannel，拒绝 keep-N 清理；"
                    "请改用 --keep 0 或 --keep 1"
                )

            rows = conn.execute(_KEEP_N_SQL, (thread_id, keep)).fetchall()
            kept_by_ns: dict[str, list[str]] = defaultdict(list)
            for row in rows:
                kept_by_ns[str(row["checkpoint_ns"])].append(str(row["checkpoint_id"]))

            for namespace, kept in kept_by_ns.items():
                unkept = conn.execute(
                    "SELECT count(*) AS n FROM checkpoints "
                    "WHERE thread_id = %s AND checkpoint_ns = %s "
                    "AND checkpoint_id <> ALL(%s)",
                    (thread_id, namespace, kept),
                ).fetchone()
                deleted += int(unkept["n"])

                conn.execute(_DELETE_WRITES_SQL, (thread_id, namespace, kept))
                freed = conn.execute(
                    _DELETE_CHECKPOINTS_SQL, (thread_id, namespace, kept)
                ).fetchall()
                conn.execute(_CLEAR_PARENT_SQL, (thread_id, namespace, kept, kept))

                referenced = conn.execute(
                    _REFERENCED_BLOBS_SQL, (thread_id, namespace)
                ).fetchall()
                still_referenced = {
                    (str(row["channel"]), str(row["version"])) for row in referenced
                }
                garbage: dict[str, list[str]] = defaultdict(list)
                for row in freed:
                    key = (str(row["channel"]), str(row["version"]))
                    if key not in still_referenced:
                        garbage[key[0]].append(key[1])
                for channel, versions in garbage.items():
                    conn.execute(
                        _DELETE_BLOBS_SQL,
                        (thread_id, namespace, channel, versions),
                    )
    return deleted


def _close(saver: Any) -> None:
    """关闭连接池；脚本退出前调用，避免留下后台重连线程。"""
    pool = getattr(saver, "conn", None)
    close = getattr(pool, "close", None)
    if callable(close):
        close()


def _prune_thread(saver: Any, thread_id: str, keep: int) -> tuple[str, int]:
    """清理一个 thread，返回（结果描述, 删除的 checkpoint 数）。"""
    if keep == 0:
        saver.prune([thread_id], strategy="delete")
        return "已删除全部 checkpoint", 0
    if keep == 1:
        saver.prune([thread_id], strategy="keep_latest")
        return "已保留最近 1 个 checkpoint", 0
    removed = _prune_keep(saver, thread_id, keep)
    return f"已保留最近 {keep} 个 checkpoint，删除 {removed} 个", removed


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="清理 PostgreSQL checkpointer")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="处理库内所有 thread（分页）")
    target.add_argument(
        "--thread",
        action="append",
        default=[],
        metavar="THREAD_ID",
        help="指定 thread_id，可重复",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=1,
        help="每个 thread 保留最近 N 个 checkpoint；0 表示全部删除（默认 1）",
    )
    parser.add_argument("--dsn", default=None, help="覆盖 AGENT_CHECKPOINT_DSN")
    parser.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=f"--all 每页处理的 thread 数（默认 {DEFAULT_PAGE_SIZE}）",
    )
    args = parser.parse_args(argv)
    if args.keep < 0:
        parser.error("--keep 不能为负数")
    if args.page_size < 1:
        parser.error("--page-size 必须为正数")

    updates: dict[str, Any] = {
        "checkpointer_type": "postgres",
        # 版本校验必须先于任何写入，因此这里始终跳过 setup()。
        "agent_checkpoint_skip_setup": True,
    }
    if args.dsn:
        updates["agent_checkpoint_dsn"] = SecretStr(args.dsn)
    settings = settings.model_copy(update=updates)

    try:
        saver = build_checkpointer(settings)
    except CheckpointerConfigError as exc:
        print(f"无法连接 PostgreSQL checkpointer：{exc}")
        return 2

    try:
        try:
            version = _assert_schema_matches(saver)
        except PruneRefused as exc:
            print(f"拒绝运行：{exc}")
            return 3

        batches = (
            _thread_batches(saver, args.page_size)
            if args.all
            else [[str(item) for item in args.thread]]
        )
        total_threads = 0
        total_removed = 0
        for batch in batches:
            for thread_id in batch:
                try:
                    message, removed = _prune_thread(saver, thread_id, args.keep)
                    total_removed += removed
                    print(f"{thread_id}: {message}")
                except Exception as exc:  # noqa: BLE001 - 单个 thread 失败不影响其它
                    print(f"{thread_id}: 清理失败：{exc}")
            total_threads += len(batch)

        if total_threads == 0:
            print(f"没有需要清理的 thread（表版本 {version}）。")
            return 0
        print(
            f"完成：处理 {total_threads} 个 thread"
            + (f"，删除 {total_removed} 个 checkpoint" if total_removed else "")
        )
        return 0
    finally:
        _close(saver)


if __name__ == "__main__":
    raise SystemExit(main())
