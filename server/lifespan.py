"""应用生命周期：后台会话清理任务与关闭期资源释放。"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from fiagent.config import Settings
from fiagent.processes import registry as background_registry
from server import retention

log = logging.getLogger(__name__)


async def retention_sweep(
    settings: Settings,
    checkpointer_provider,
    protected_provider=None,
) -> None:
    """后台会话清理：先跑一轮，之后按配置间隔重复。

    一轮做两件事，判据互相独立：按保留期删除过期会话
    （:func:`server.retention.purge_expired`），按数量上限裁剪每用户会话数
    （:func:`server.retention.enforce_cap`）。写入口只在新会话创建路径上，
    这里的数量裁剪是兜底：覆盖"上限被调小""创建时被保护而超额"两类情形。

    放进线程执行：清理要打开每个用户的 SQLite，不能阻塞事件循环。
    ``postgres`` 模式下额外传入共享 saver，让过期会话的 checkpoint 一并清理；
    其它模式传 ``None``，沿用原来的 SQLite 文件删除逻辑。
    """
    interval = max(settings.agent_session_sweep_seconds, 60)

    def _sweep_once() -> int:
        saver = (
            checkpointer_provider()
            if settings.checkpointer_type == "postgres"
            else None
        )
        expired = retention.purge_expired(settings, checkpointer=saver)
        capped = retention.enforce_cap(
            settings,
            checkpointer=saver,
            protected=protected_provider,
        )
        return expired + capped

    while True:
        try:
            await asyncio.to_thread(_sweep_once)
        except Exception as exc:  # noqa: BLE001 - 清理失败不能终止服务
            log.warning("会话清理失败：%s", exc)
        await asyncio.sleep(interval)


def make_lifespan(
    settings: Settings,
    checkpointer_provider,
    on_shutdown=None,
    protected_provider=None,
):
    """构造应用生命周期：启动清理任务，关闭时取消并释放外部连接。

    Args:
        settings: 配置对象。
        checkpointer_provider: ``() -> checkpointer``，供保留期清理使用。
        on_shutdown: 进程退出前的清理回调（关闭 MCP 连接、检查点连接与连接池）。
            放在 lifespan 而不是 ``atexit``：uvicorn 关闭时会先跑 lifespan，
            此时事件循环仍在，stdio 子进程才能被正常回收；清理任务已在此
            之前取消，不会有后台线程继续读写已释放的连接。
        protected_provider: ``principal -> set[thread_id]``，数量裁剪时跳过这些
            会话（本进程内仍有轮次在跑）。缺省不保护任何会话。
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task: asyncio.Task[None] | None = None
        # 两项清理任一启用就需要后台任务：保留期与数量上限互相独立，
        # 关掉保留期（0 天）不应连带关掉数量裁剪。
        if (
            settings.agent_session_retention_days > 0
            or settings.agent_session_max_per_user > 0
        ):
            task = asyncio.create_task(
                retention_sweep(
                    settings,
                    checkpointer_provider,
                    protected_provider,
                )
            )
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if on_shutdown is not None:
                # MCP 关闭会等子进程退出，放到线程里避免阻塞事件循环的收尾
                await asyncio.to_thread(on_shutdown)
            # 后台命令脱离事件流，必须在这里显式回收，否则进程会随服务一起变成孤儿。
            await asyncio.to_thread(background_registry.stop_all)

    return lifespan
