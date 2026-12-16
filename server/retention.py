"""会话保留期清理与数量裁剪：按最后更新时间回收会话与检查点。

产品约定（2026-11）：会话正文默认只保留 **3 天**，可用
``AGENT_SESSION_RETENTION_DAYS`` 调整，``0`` 表示关闭自动清理；单用户会话数
上限默认 **50** 条，可用 ``AGENT_SESSION_MAX_PER_USER`` 调整，``0`` 表示不限。

两种清理是**互相独立**的判据，共用同一套删除动作：

* 保留期：``updated_at < now - days``，无论数量多少都删；
* 数量上限：按 ``updated_at`` 升序删除超出部分，与时间无关。

为什么在应用内做、而不是交给运维脚本：

* 清理对象是"每个用户的 sessions.db + checkpoints.sqlite"，路径规则只存在于
  :mod:`server.isolation`（:func:`isolation.user_space`），本模块不再自行拼路径；
* 单进程部署下没有独立调度器，应用内的后台任务成本最低；
* 同时提供 :func:`purge_expired` / :func:`enforce_cap` 给脚本与请求路径直接调用，
  不把逻辑埋在调度器里。

清理顺序是先删注册表、再删检查点：即使第二步失败，会话也不会再出现在列表里；
反过来则会留下"列表有、点进去空"的残影。
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from fiagent.config import Settings
from server import isolation, sessions

log = logging.getLogger(__name__)


def purge_expired(settings: Settings, *, now: float | None = None, checkpointer=None) -> int:
    """删除所有用户下超过保留期的会话，返回清理条数。

    遍历 ``agent_state_root`` 的直接子目录。单用户目录异常（权限、损坏的库）
    只记录警告并跳过，不影响其它用户——清理任务不能因为一个坏目录整体失败。

    Args:
        settings: 配置对象。
        now: 时间基准覆盖（测试用）。
        checkpointer: ``postgres`` 模式下的共享 saver；其它模式忽略。
            为 ``None`` 时，postgres 模式只删注册表、不删检查点，并记录警告。
    """
    days = settings.agent_session_retention_days
    if days <= 0:
        return 0

    cutoff = (time.time() if now is None else now) - days * 86_400
    root = settings.agent_state_root
    if not root.is_dir():
        return 0

    total = 0
    for user_dir in root.iterdir():
        if not user_dir.is_dir():
            continue
        try:
            space = isolation.user_space(settings, user_dir.name, state_root=root)
        except ValueError as exc:
            # 目录名不是合法 principal（例如运维手工放进来的备份目录），不处理。
            log.warning("会话清理跳过 %s：%s", user_dir.name, exc)
            continue
        # 没有注册表就什么都不用清理：读一次就会建库，清理任务不该有写盘副作用。
        if not space.sessions_db_path.exists() and not space.sessions_path.exists():
            continue
        try:
            thread_ids = sessions.expired_thread_ids(space.sessions_path, cutoff)
        except Exception as exc:  # noqa: BLE001 - 单个用户的坏库不能拖垮整轮清理
            log.warning("会话清理跳过 %s：%s", user_dir.name, exc)
            continue

        removed_here = 0
        for thread_id in thread_ids:
            try:
                if not sessions.remove_session(space.sessions_path, thread_id):
                    continue
                removed_here += 1
                _delete_checkpoints(
                    settings,
                    space.checkpoints_path,
                    thread_id,
                    checkpointer=checkpointer,
                )
                _delete_traces(space.traces_db_path, thread_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("会话清理失败 %s/%s：%s", user_dir.name, thread_id, exc)
        total += removed_here

    if total:
        log.info("会话保留期清理完成：删除 %s 条（保留 %s 天）", total, days)
    return total


def enforce_cap(
    settings: Settings,
    *,
    checkpointer=None,
    protected: Callable[[str], set[str]] | None = None,
) -> int:
    """把每个用户的会话数裁剪到 ``agent_session_max_per_user``，返回删除条数。

    与 :func:`purge_expired` 的差别是判据只与数量有关：按最后更新时间升序删除
    超出上限的部分，哪怕它们都在保留期内。``limit <= 0`` 表示不限制。

    遍历 ``agent_state_root`` 的直接子目录，单个用户目录异常（权限、损坏的库）
    只记录警告并跳过。

    Args:
        settings: 配置对象。
        checkpointer: ``postgres`` 模式下的共享 saver；其它模式忽略。为 ``None``
            时 postgres 模式只删注册表、不删检查点，并记录警告。
        protected: ``principal -> 不得删除的 thread_id 集合``。进程内正在跑的轮次
            传进来，避免把"用户当前正在对话的会话"裁掉；被跳过的会话不占删除
            名额，删除顺延到下一个最早的会话，只有在候选全部被保护时才高于上限。
    """
    limit = settings.agent_session_max_per_user
    if limit <= 0:
        return 0

    root = settings.agent_state_root
    if not root.is_dir():
        return 0

    total = 0
    for user_dir in root.iterdir():
        if not user_dir.is_dir():
            continue
        try:
            space = isolation.user_space(settings, user_dir.name, state_root=root)
        except ValueError as exc:
            log.warning("会话数量裁剪跳过 %s：%s", user_dir.name, exc)
            continue
        # 没有注册表就什么都不用裁剪：读一次就会建库，清理不该有写盘副作用。
        if not space.sessions_db_path.exists() and not space.sessions_path.exists():
            continue
        keep = set() if protected is None else set(protected(space.principal))
        try:
            evicted = sessions.prune_to_limit(space.sessions_path, limit, preserve=keep)
        except Exception as exc:  # noqa: BLE001 - 单个用户的坏库不能拖垮整轮清理
            log.warning("会话数量裁剪跳过 %s：%s", user_dir.name, exc)
            continue

        for thread_id in evicted:
            try:
                _delete_checkpoints(
                    settings,
                    space.checkpoints_path,
                    thread_id,
                    checkpointer=checkpointer,
                )
                _delete_traces(space.traces_db_path, thread_id)
            except Exception as exc:  # noqa: BLE001 - 注册表已删，检查点失败不回滚
                log.warning("会话数量裁剪删除检查点失败 %s/%s：%s", user_dir.name, thread_id, exc)
        total += len(evicted)

    if total:
        log.info("会话数量裁剪完成：删除 %s 条（上限 %s 条/用户）", total, limit)
    return total


def _delete_checkpoints(
    settings: Settings,
    path: Path,
    thread_id: str,
    *,
    checkpointer=None,
) -> None:
    """删除某个线程的全部检查点；库/表不存在时静默跳过。

    SQLite 模式不复用 ``CheckpointerPool``：清理任务要处理"本进程从未打开过"
    的用户，为它常驻一个连接反而增加内存与文件句柄。PostgreSQL 模式则复用
    应用级共享 saver（连接池），并用 ``prune(strategy="delete")`` 一次事务删净
    三张表，避免产生孤儿 blob/write。
    """
    if settings.checkpointer_type == "postgres":
        if checkpointer is None:
            log.warning(
                "PostgreSQL 检查点清理缺少共享 checkpointer，跳过 thread=%s", thread_id
            )
            return
        checkpointer.prune([thread_id], strategy="delete")
        return

    if not path.exists():
        return
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(path), timeout=10.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            ).fetchone()
            if table is None:
                return
            SqliteSaver(conn).delete_thread(thread_id)
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - 检查点删除失败不回滚注册表删除
        log.warning("检查点清理失败 %s：%s", thread_id, exc)


def _delete_traces(path: Path, thread_id: str) -> None:
    """删除会话对应的轨迹行；库不存在时什么都不做。"""
    try:
        from fiagent.tracing.store import delete_thread_traces

        delete_thread_traces(path, thread_id)
    except Exception as exc:  # noqa: BLE001 - 轨迹清理失败不影响会话清理
        log.warning("轨迹清理失败 %s：%s", thread_id, exc)
