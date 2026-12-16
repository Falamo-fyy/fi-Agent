"""运行时上下文：把"启动时构造一次"的配置与"每次调用可能变化"的变量显式传下去。

LangChain 1.0 的运行时上下文由 ``StateGraph(context_schema=...)`` 声明，
工具通过签名中的 ``runtime: ToolRuntime`` 显式接收——不使用隐式的
``get_config()`` 全局访问。这样依赖关系在类型检查层面可见，
配置来源也只有 ``config.py`` 一个。

阶段 4 的收口约定：

* **静态配置**（模型、截断上限、安全规则）→ :class:`fiagent.config.Settings`，启动时构造一次；
* **会话变量**（``thread_id``）→ :class:`RuntimeContext` + ``RunnableConfig.configurable``；
* **单次运行可覆盖的工作目录** → :class:`RuntimeContext.workspace_root`（缺省回落到 Settings）。
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..session.cancellation import TurnCancellation
from ..config import CheckpointerConfigError, Settings, validate_settings

if TYPE_CHECKING:
    from langchain.tools import ToolRuntime

log = logging.getLogger(__name__)

#: 同一进程内串行化 PostgresSaver.setup()。多进程同时首次启动时仍可能撞上
#: 迁移表主键冲突，此时用 ``AGENT_CHECKPOINT_SKIP_SETUP=true`` 跳过即可。
_POSTGRES_SETUP_LOCK = threading.Lock()


@dataclass(frozen=True)
class RuntimeContext:
    """随每次 Agent 调用传递的运行时上下文。

    Attributes:
        settings: 启动时构造一次的配置对象（工具截断上限、路径边界等）。
        thread_id: 会话标识，用于 LangGraph checkpoint 恢复。
        workspace_root: 单次运行的工作目录覆盖；``None`` 表示用 ``settings.workspace_root``。
        cancellation: 本轮中断信号；HTTP 停止接口 / 客户端断开时由服务层触发。
            ``None`` 表示没有中断能力（CLI、测试），行为与旧版一致。
    """

    settings: Settings
    thread_id: str = "default"
    workspace_root: Path | None = None
    cancellation: TurnCancellation | None = None
    #: 本轮使用的模型实例与标识。上下文压缩要读模型的 ``profile.max_input_tokens``
    #: 来判断窗口，而模型实例由装配层持有；显式传下来，避免压缩层反向 import
    #: ``server.models``。``None`` 表示未提供（压缩按"窗口未知"处理）。
    model: Any = None
    model_id: str = ""
    #: 压缩专用模型（``COMPACTION_MODEL`` 的解析结果）。Web 层由模型注册表按用户
    #: 清单解析（实例进缓存）后传入，自动压缩、overflow 补救与 /compact 共用同一
    #: 份实例；``None`` 表示未提供，压缩服务按配置自行回退（CLI / 测试路径）。
    compaction_model: Any = None
    compaction_model_id: str = ""
    #: Trace callbacks（仅 Web 的轨迹请求注入）。压缩摘要复用同一组
    #: callback，才能把压缩模型请求也纳入轨迹。
    trace_callbacks: list[Any] | None = None

    @property
    def root(self) -> Path:
        """本次运行的工作目录根。"""
        return self.workspace_root or self.settings.workspace_root

    def configurable(self) -> dict[str, object]:
        """转换为 LangGraph ``configurable``，承载会话级变量。"""
        return {"thread_id": self.thread_id}


def settings_from_runtime(runtime: Any) -> Settings:
    """从注入的 ``ToolRuntime`` 中取出配置对象（显式，不使用隐式 get_config）。

    Args:
        runtime: 工具签名中的 ``ToolRuntime`` 注入对象。

    Returns:
        启动时构造一次的 :class:`Settings` 实例。

    Raises:
        ValueError: 调用方未通过 ``fiagent.invoke(..., context=...)`` 传入上下文时。
    """
    context = getattr(runtime, "context", None)
    settings = getattr(context, "settings", None)
    if not isinstance(settings, Settings):
        raise ValueError(
            "工具缺少运行时配置：请通过 agent.invoke(..., context=RuntimeContext(settings=...)) 传入。"
        )
    return settings


def workspace_root_from_runtime(runtime: Any) -> Path:
    """取出本次运行的工作目录根（支持单次覆盖）。"""
    context = getattr(runtime, "context", None)
    root = getattr(context, "root", None)
    if isinstance(root, Path):
        return root
    return settings_from_runtime(runtime).workspace_root


def thread_id_from_runtime(runtime: Any) -> str | None:
    """从 ``RunnableConfig`` 里取会话标识（``configurable.thread_id``）。"""
    config = getattr(runtime, "config", None) or {}
    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id is not None else None


def idempotency_key_from_runtime(runtime: Any) -> str | None:
    """由已持久化的会话标识与工具调用 id 派生幂等键。

    两个输入都来自 checkpoint 里已有的数据：``thread_id`` 由调用方经
    ``configurable`` 注入；``tool_call_id`` 写在模型节点返回的
    ``AIMessage.tool_calls`` 里，该 super-step 结束后才执行工具节点。
    因此无论重试多少次、跨进程恢复多少次，同一个工具调用得到的键都相同。

    **不使用随机数**：``uuid4()`` 之类的值在节点内生成后若随异常一起丢失，
    重试会生成新键，幂等保证直接失效。

    Args:
        runtime: 工具签名中的 ``ToolRuntime``（或任何带 ``config`` /
            ``tool_call_id`` 属性的对象）。

    Returns:
        64 位十六进制字符串；缺少任一输入时返回 ``None``，调用方按
        "本次调用没有幂等保证"处理。
    """
    thread_id = thread_id_from_runtime(runtime)
    tool_call_id = getattr(runtime, "tool_call_id", None)
    if not thread_id or not tool_call_id:
        return None
    return hashlib.sha256(f"{thread_id}|{tool_call_id}".encode()).hexdigest()


def node_attempt_from_runtime(runtime: Any) -> int:
    """当前节点的尝试次数（1 起，跨重试递增）。

    取不到时按首次调用处理。该值每次 attempt 会重置，**不可**用作幂等键的
    组成部分——它只用于"首次走主链路、重试走降级链路"这类判断与日志。

    Args:
        runtime: 节点函数的 ``Runtime``，或工具的 ``ToolRuntime``。

    Returns:
        正整数；无法读取时返回 ``1``。
    """
    info = getattr(runtime, "execution_info", None)
    attempt = getattr(info, "node_attempt", None)
    if isinstance(attempt, int) and attempt > 0:
        return attempt
    return 1


def collect_interrupts(state: Any) -> list[Any]:
    """从图状态快照里收集所有待处理中断（容忍不同版本的快照结构）。

    放在 runtime 层是因为它有多个消费者：SSE 事件流（审批 / 提问载荷）、
    checkpoint 写入前的"挂起态"保护（压缩与系统说明都必须在非挂起态写）。
    两处各写一遍会让"什么算挂起"随版本漂移。
    """
    tasks = getattr(state, "tasks", None) or []
    interrupts: list[Any] = []
    for task in tasks:
        found = getattr(task, "interrupts", None) or ()
        interrupts.extend(found)
    return interrupts


def build_checkpointer(settings: Settings, *, path: Path | None = None) -> Any | None:
    """按配置构建 LangGraph checkpointer（会话恢复的唯一机制）。

    * ``none``：不启用检查点；
    * ``memory``：进程内检查点（重启即失效，适合测试与短会话）；
    * ``sqlite``：落盘的检查点，跨进程、跨重启都能用 ``thread_id`` 恢复会话；
    * ``postgres``：共享 PostgreSQL 库 + 连接池，适合 Web 多实例部署。
      所有用户共用一套 checkpoint 表，隔离由应用层的 ``thread_id`` 前缀校验承担
      （见 ``server.isolation``）；``AGENT_CHECKPOINT_DSN`` 未配置时直接抛
      :class:`CheckpointerConfigError`，不回退到 memory/sqlite。

    Args:
        settings: 配置对象，决定类型与默认文件位置。
        path: 覆盖 SQLite 文件位置（多用户部署按用户分配独立库文件时使用）。
            仅对 ``sqlite`` 生效；``none`` / ``memory`` / ``postgres`` 忽略该参数。

    Raises:
        CheckpointerConfigError: ``postgres`` 模式缺少 DSN、依赖未安装或建表失败。
    """
    # 重试与幂等键都以"上一 super-step 已落盘"为前提；非持久化检查点不阻止启动
    # （测试与短会话仍需要它），但必须让部署方看到这条能力缺失。
    if settings.checkpointer_type in {"none", "memory"}:
        log.warning(
            "检查点类型 %s 不跨进程持久化：进程重启后会话历史、幂等键与 Saga 进度全部丢失",
            settings.checkpointer_type,
        )
    if settings.checkpointer_type == "none":
        return None
    if settings.checkpointer_type == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    if settings.checkpointer_type == "postgres":
        return _build_postgres_checkpointer(settings)

    from langgraph.checkpoint.sqlite import SqliteSaver

    target = (path or settings.checkpointer_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    # 直接持有连接：``from_conn_string`` 返回的是上下文管理器，
    # 退出即关闭连接，不适合"整个进程持有同一个会话"的用法。
    conn = sqlite3.connect(str(target), check_same_thread=False, timeout=10.0)
    # WAL：读写不互相阻塞；busy_timeout 让并发写等待而不是立刻抛 locked；
    # synchronous=NORMAL 在 WAL 下兼顾崩溃安全与写入开销。
    # 前提是这条连接由 CheckpointerPool 长期持有：WAL 需要维护 ``-shm``，
    # 而"每次调用新建连接、用完即关"的短连接模式会让部分连接拿不到 WAL
    # 索引而降级为只读（见 server.sessions 里同类问题的记录）。
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return SqliteSaver(conn)


def _build_postgres_checkpointer(settings: Settings) -> Any:
    """构建共享的 PostgreSQL checkpointer（连接池生命周期与应用一致）。

    ``ConnectionPool`` 只在进程内创建一次，由 ``CheckpointerPool`` 缓存并复用；
    每次请求都新建 pool 会把连接数打满，也会让 ``setup()`` 反复执行。
    """
    # 与启动校验共用同一份错误文案：缺 DSN 时在构建阶段直接失败，不静默回退。
    validate_settings(settings)
    dsn = settings.agent_checkpoint_dsn
    # validate_settings 已保证 DSN 非空；这里仅收窄类型。
    if dsn is None:
        raise CheckpointerConfigError("AGENT_CHECKPOINT_DSN 为空")

    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
    except ImportError as exc:  # pragma: no cover - 依赖缺失只可能是部署问题
        raise CheckpointerConfigError(
            "postgres checkpointer 依赖未安装：请先执行 uv sync "
            "（需要 langgraph-checkpoint-postgres、psycopg[binary]、psycopg-pool）"
        ) from exc

    pool = ConnectionPool(
        dsn.get_secret_value(),
        max_size=settings.agent_checkpoint_pool_size,
        max_idle=300.0,
        open=True,
        kwargs={"autocommit": True, "row_factory": dict_row},
    )
    saver = PostgresSaver(pool)
    if settings.agent_checkpoint_skip_setup:
        return saver
    try:
        with _POSTGRES_SETUP_LOCK:
            # setup() 内部是 CREATE TABLE IF NOT EXISTS + 迁移版本表，重复调用幂等。
            saver.setup()
    except Exception as exc:
        # 建表失败时释放连接池，避免进程里残留一堆重试线程。
        pool.close()
        raise CheckpointerConfigError(
            f"初始化 PostgreSQL 检查点表失败：{exc}。"
            "请检查 AGENT_CHECKPOINT_DSN、网络连通性与账号的建表权限；"
            "若表已由 DDL 账号预建，可设置 AGENT_CHECKPOINT_SKIP_SETUP=true。"
        ) from exc
    return saver
