"""按用户备份助手状态目录（SQLite 在线备份 + PostgreSQL 检查点 + 模型配置）。

用法::

    uv run python scripts/dev/backup_state.py                     # 备份到 <state_root>/../backup
    uv run python scripts/dev/backup_state.py --output D:/backup --keep 7

为什么不用 ``cp``：``checkpoints.sqlite`` 与 ``sessions.db`` 可能在写入中途被复制，
得到撕裂快照；``sqlite3.Connection.backup`` 会生成一致性快照。

``CHECKPOINTER_TYPE=postgres`` 时检查点不在文件里，改由 ``pg_dump`` 导出
``checkpoints`` / ``checkpoint_blobs`` / ``checkpoint_writes`` /
``checkpoint_migrations`` 四张表（schema + 数据，恢复用 ``psql -f``）。缺
``pg_dump`` 或导出失败时脚本以非零码退出，**不会**打印"备份完成"——静默跳过
会让人误以为已经有备份。

**不默认备份密钥文件**（``.models.key``）：把它和数据放在同一个备份里，等于
加密没有意义。需要连同密钥一起备份时显式加 ``--include-key``，并把备份介质
按密钥同等敏感度管理。
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

from fiagent.config import Settings, get_settings
from server import isolation

#: pg_dump 需要导出的表。``checkpoint_migrations`` 决定恢复后能否被当前版本识别，
#: 因此即使它只有几行也必须一起导出。
PG_TABLES = (
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
)

#: pg_dump 导出文件名（与 ``state/`` 目录并列）。
PG_DUMP_NAME = "checkpoints.postgres.sql"


class BackupError(RuntimeError):
    """备份无法完成（缺 pg_dump、pg_dump 失败、DSN 缺失等）。"""


def _backup_db(source: Path, target: Path) -> None:
    """用 SQLite 在线备份 API 生成一致性快照。

    源库正常读写打开（而不是 ``mode=ro``）：只读连接在部分文件系统上仍需要
    写 ``-shm``，会失败；备份脚本本身运行在数据目录属主下。
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(source), timeout=10.0)
    try:
        dst = sqlite3.connect(str(target), timeout=10.0)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def _copy_if_exists(source: Path, target: Path) -> None:
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _pg_dump(dsn: str, target: Path) -> None:
    """导出 PostgreSQL 检查点表；缺依赖或失败直接抛 :class:`BackupError`。"""
    binary = shutil.which("pg_dump")
    if binary is None:
        raise BackupError(
            "未找到 pg_dump，postgres 模式的检查点无法备份。"
            "请安装 PostgreSQL 客户端工具，或改用 CHECKPOINTER_TYPE=sqlite"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        binary,
        f"--dbname={dsn}",
        "--no-owner",
        "--no-privileges",
        "--format=plain",
        f"--file={target}",
    ]
    for table in PG_TABLES:
        command.append(f"--table={table}")
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise BackupError(f"pg_dump 失败（退出码 {completed.returncode}）：{detail}")


def backup(
    settings: Settings,
    output_root: Path,
    *,
    state_root: Path | None = None,
    include_key: bool = False,
    keep: int = 7,
) -> Path:
    """执行一次备份，返回本次快照目录。

    失败时删除半成品快照目录再抛出，避免 ``_prune`` 把残缺快照当成有效备份保留。
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target_root = output_root / stamp
    root = (state_root or settings.agent_state_root).expanduser().resolve()

    try:
        for user_dir in sorted(root.iterdir()) if root.is_dir() else []:
            if not user_dir.is_dir():
                continue
            try:
                space = isolation.user_space(settings, user_dir.name, state_root=root)
            except ValueError:
                # 目录名不是合法 principal（运维手工放进来的目录），不处理。
                continue
            target = target_root / "state" / user_dir.name
            # 两个库都按"存在就备份"处理：postgres 模式下可能残留旧的 sqlite 检查点。
            if space.sessions_db_path.exists():
                _backup_db(space.sessions_db_path, target / space.sessions_db_path.name)
            if space.checkpoints_path.exists():
                _backup_db(space.checkpoints_path, target / space.checkpoints_path.name)

        profiles_root = settings.web_model_profiles_dir.expanduser().resolve()
        if profiles_root.is_dir():
            for user_dir in sorted(profiles_root.iterdir()):
                if user_dir.is_dir():
                    _copy_if_exists(
                        user_dir / "models.json",
                        target_root / "model-profiles" / user_dir.name / "models.json",
                    )
            if include_key:
                _copy_if_exists(
                    profiles_root / ".models.key",
                    target_root / "model-profiles" / ".models.key",
                )

        if settings.checkpointer_type == "postgres":
            dsn = settings.agent_checkpoint_dsn
            if dsn is None or not dsn.get_secret_value().strip():
                raise BackupError(
                    "CHECKPOINTER_TYPE=postgres 但未配置 AGENT_CHECKPOINT_DSN，无法备份检查点"
                )
            _pg_dump(dsn.get_secret_value(), target_root / PG_DUMP_NAME)
    except BaseException:
        shutil.rmtree(target_root, ignore_errors=True)
        raise

    _prune(output_root, keep)
    return target_root


def _prune(output_root: Path, keep: int) -> None:
    """只保留最近 ``keep`` 次快照（按目录名时间戳排序）。"""
    if keep <= 0 or not output_root.is_dir():
        return
    snapshots = sorted((item for item in output_root.iterdir() if item.is_dir()), reverse=True)
    for stale in snapshots[keep:]:
        shutil.rmtree(stale, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="备份 assistant 状态目录")
    parser.add_argument(
        "--state-root",
        type=Path,
        default=None,
        help=f"状态父目录（默认 {settings.agent_state_root}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.agent_state_root.parent / "backup",
        help="备份输出父目录",
    )
    parser.add_argument("--keep", type=int, default=7, help="保留最近几份快照，0 表示不清理")
    parser.add_argument(
        "--include-key",
        action="store_true",
        help="同时备份 .models.key（会降低加密备份的意义，仅在受控介质上使用）",
    )
    args = parser.parse_args(argv)

    try:
        target = backup(
            settings,
            args.output.expanduser().resolve(),
            state_root=(
                args.state_root.expanduser().resolve() if args.state_root is not None else None
            ),
            include_key=args.include_key,
            keep=args.keep,
        )
    except BackupError as exc:
        print(f"备份失败：{exc}")
        return 2

    print(f"备份完成：{target}")
    if settings.checkpointer_type == "postgres":
        print(f"检查点导出：{target / PG_DUMP_NAME}（恢复用 psql -f）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
