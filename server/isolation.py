"""按用户隔离的存储布局与身份规约。

职责边界：本模块只回答"某个 principal 应该用哪个目录 / 哪个文件"，以及
"会话标识是否属于该 principal"。**不做任何 HTTP 处理**，也不读请求对象——
因此可以被路由、测试和启动自检共同复用，不会出现两处各写一套路径规则。

隔离模型（每一项对应一个物理位置）：

============================  ==================================================
资源                          路径
============================  ==================================================
工作区                        ``settings.workspace_root``（单用户本地，全进程共用）
检查点                        ``<agent_state_root>/<principal>/checkpoints.sqlite``
会话注册表                    ``<agent_state_root>/<principal>/sessions.db``
                              （``sessions_path`` 仍给出兼容的 ``sessions.json``，
                              ``server.sessions`` 会映射到同目录库文件并迁移旧 JSON）
自定义模型                    ``<web_model_profiles_dir>/<principal>/models.json``（既有）
============================  ==================================================

**为什么状态目录仍按 principal 分**：默认只有 ``local`` 一个身份，但把 principal
维度留在路径里，接入认证时只需替换身份中间件，不用迁移已有会话与检查点。
工作区不按 principal 分——单用户本地部署下它就是用户的项目目录。
"""

from __future__ import annotations

import logging
import os
import re
import stat
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fiagent.config import Settings
from server.model_profiles import validate_principal
from server.sessions import DB_NAME as SESSIONS_DB_NAME

log = logging.getLogger(__name__)

#: 会话注册表的旧 JSON 文件名。只作为迁移来源与调用方兼容契约保留：
#: ``server.sessions`` 会把以它结尾的路径映射到同目录的 ``sessions.db``。
LEGACY_SESSIONS_FILE = "sessions.json"

#: sqlite 模式下每用户的检查点库文件名。
CHECKPOINTS_FILE = "checkpoints.sqlite"

#: 会话标识的形状：``<principal>-<4~32 位十六进制>``。
#: 前缀由服务端生成，客户端传入的标识必须命中该形状才进入后续校验。
_THREAD_SUFFIX_PATTERN = re.compile(r"[0-9a-f]{4,32}")

#: 单个用户状态目录名。与 principal 同名，便于运维对账。
def _space_name(principal: str) -> str:
    return validate_principal(principal)


@dataclass(frozen=True)
class UserSpace:
    """一个 principal 的全部物理位置。"""

    principal: str
    workspace_root: Path
    state_dir: Path
    #: 旧 JSON 契约路径（``sessions.json``）：调用方与 ``server.sessions`` 用它定位库。
    sessions_path: Path
    #: 会话注册表库（``sessions.db``），是唯一事实来源。
    sessions_db_path: Path
    #: 轨迹事实源与投影（``traces.db``），随会话删除/保留期清理。
    traces_db_path: Path
    checkpoints_path: Path


def user_space(
    settings: Settings, principal: str, *, state_root: Path | None = None
) -> UserSpace:
    """计算（不创建）某个 principal 的存储布局。

    Args:
        settings: 配置对象，提供工作区与状态父目录。
        principal: 已归一化的用户标识（默认 ``local``）。
        state_root: 覆盖状态父目录（测试隔离用）；缺省取
            ``settings.agent_state_root``。所有文件名在此统一拼装，调用方
            不得自行拼接——文件更名只应改动本函数。

    Raises:
        InvalidPrincipalError: 标识含非法字符（会被 ``validate_principal`` 拦下，
            同时阻断 ``../`` 之类的目录穿越）。
    """
    name = _space_name(principal)
    parent = settings.agent_state_root if state_root is None else state_root
    state_dir = parent / name
    return UserSpace(
        principal=name,
        workspace_root=settings.workspace_root,
        state_dir=state_dir,
        sessions_path=state_dir / LEGACY_SESSIONS_FILE,
        sessions_db_path=state_dir / SESSIONS_DB_NAME,
        traces_db_path=state_dir / "traces.db",
        checkpoints_path=state_dir / CHECKPOINTS_FILE,
    )


def ensure_private_dir(path: Path) -> Path:
    """创建目录并收紧权限。

    Unix 下设为 ``0700``（仅属主可读写进入）。Windows 的 ``chmod`` 只改只读位，
    真正的隔离靠"目录不在共享父目录下"这一部署约束——所以 Windows 上这里
    只做创建，不做无效权限设置，并在失败时不影响启动。
    """
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            path.chmod(stat.S_IRWXU)
        except OSError:
            # 挂载点可能不允许改权限；目录已创建，隔离边界由上层路径校验保证。
            pass
    return path


def prepare(settings: Settings, principal: str) -> UserSpace:
    """计算并创建某个 principal 的工作区与状态目录。"""
    space = user_space(settings, principal)
    ensure_private_dir(space.workspace_root)
    ensure_private_dir(space.state_dir)
    return space


def new_thread_id(principal: str) -> str:
    """生成带 principal 前缀的会话标识（``u12-a1b2c3d4``）。"""
    return f"{_space_name(principal)}-{uuid.uuid4().hex[:8]}"


def thread_id_belongs_to(principal: str, thread_id: str) -> bool:
    """只做**形状**判断：标识前缀是否等于该 principal。

    这不是最终裁决——真实归属以"该用户的会话注册表里是否存在这条记录"为准
    （见 :mod:`server.sessions`）。两层都需要：形状判断挡掉明显伪造的标识，
    注册表判断挡掉同前缀下不可能的跨用户情形。

    用"前缀 + 后缀全匹配"而不是一条带命名组的正则：principal 本身允许含
    连字符（``u-12``），正则里的 ``[A-Za-z0-9_]`` 会把这类前缀割裂成误判。
    """
    name = _space_name(principal)
    prefix = f"{name}-"
    if not (thread_id or "").startswith(prefix):
        return False
    return bool(_THREAD_SUFFIX_PATTERN.fullmatch(thread_id[len(prefix) :]))


def workspace_usage_bytes(
    root: Path, *, limit: int, skip_dirs: Iterable[str] = ()
) -> int:
    """统计工作区已占用字节数，超过 ``limit`` 立即返回（不扫全盘）。

    用于配额检查：只需要知道"是否超限"，不需要精确总量，因此一旦累计值
    超过上限就停止遍历，避免大目录把请求拖慢。

    ``skip_dirs`` 用于跳过依赖与运行态目录（``.venv`` / ``node_modules`` /
    ``.fiagent`` 等）：这些不是用户内容，计入配额会让"工作区就是项目目录"
    的本地部署一开始就超限。
    """
    skipped = {name.lower() for name in skip_dirs}
    total = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.lower() in skipped:
                                continue
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
        if total > limit:
            return total
    return total


def close_saver(instance: Any) -> None:
    """关闭 checkpointer 持有的连接或连接池；没有连接时静默跳过。

    ``SqliteSaver.conn`` 是 ``sqlite3.Connection``，``PostgresSaver.conn`` 是
    ``psycopg_pool.ConnectionPool``，两者都提供 ``close()``；
    ``InMemorySaver`` 没有 ``conn`` 属性。
    """
    conn = getattr(instance, "conn", None)
    close = getattr(conn, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as exc:  # noqa: BLE001 - 退出阶段单个连接关闭失败不能阻断收尾
        log.warning("关闭检查点连接失败：%s", exc)


class CheckpointerPool:
    """按 principal 惰性创建并缓存 checkpointer。

    ``memory`` 类型下每个用户一个 ``InMemorySaver``；``sqlite`` 类型下每个用户
    一个独立库文件；``postgres`` 类型下所有用户共享同一个 saver（共享连接池），
    隔离改由应用层的 ``thread_id`` 前缀校验承担；``none`` 返回 ``None``。
    同一 principal 重复取到同一实例，保证同一会话的多轮请求共用一份图状态。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._items: dict[str, Any] = {}
        self._shared: Any = None
        self._lock = threading.Lock()

    def get(self, principal: str, *, space: UserSpace | None = None) -> Any:
        """取（或创建）某个 principal 的 checkpointer。

        创建过程整段加锁：同步路由跑在线程池里，同一 principal 的并发首请求
        会各建一个 saver，多出来的连接无人释放，且缓存里留下哪一个是随机的。
        """
        if self._settings.checkpointer_type == "postgres":
            return self.shared()
        name = _space_name(principal)
        with self._lock:
            existing = self._items.get(name)
            if existing is not None:
                return existing
            from fiagent.orchestration.runtime import build_checkpointer

            target = (space or user_space(self._settings, name)).checkpoints_path
            instance = build_checkpointer(self._settings, path=target)
            self._items[name] = instance
            return instance

    def shared(self) -> Any:
        """postgres 模式下的进程级共享 saver；其它模式返回 ``None``。

        连接池只创建一次：``build_checkpointer`` 返回的 saver 持有 pool，
        这里缓存它即可。``setup()`` 也在首次构建时执行一次。
        """
        if self._settings.checkpointer_type != "postgres":
            return None
        with self._lock:
            if self._shared is None:
                from fiagent.orchestration.runtime import build_checkpointer

                self._shared = build_checkpointer(self._settings)
            return self._shared

    def forget(self, principal: str) -> None:
        """丢弃缓存（测试与"彻底清除某用户状态"时使用）。

        postgres 模式下 saver 是跨用户共享的，不能因为某个用户被 forget 就丢弃；
        用户数据清理走 ``prune`` / ``delete_thread``，不是这里。
        """
        if self._settings.checkpointer_type == "postgres":
            return
        with self._lock:
            self._items.pop(_space_name(principal), None)

    def close(self) -> None:
        """关闭池内全部 saver 的连接/连接池（仅在进程退出时调用）。

        FastAPI 的 lifespan 退出回调在在途响应结束后执行，此时释放连接不会
        中断正在写入的 checkpoint。缓存一并清空：退出后若有迟到请求，
        ``get`` / ``shared`` 会重新构建实例。
        """
        with self._lock:
            instances = list(self._items.values())
            if self._shared is not None:
                instances.append(self._shared)
            self._items.clear()
            self._shared = None
        for instance in instances:
            close_saver(instance)
