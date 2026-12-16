"""会话路由：注册表 CRUD 与历史恢复。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from server import isolation, sessions, turn_stats
from server.deps import NOT_FOUND_MESSAGE, ServerContext
from server.models import ModelNotConfiguredError
from server.runner import pending_approval_requests, pending_question_requests
from server.serialization import serialize_messages


class SessionRename(BaseModel):
    """会话重命名请求体。"""

    title: str = Field(min_length=1)


def build_router(ctx: ServerContext) -> APIRouter:
    settings = ctx.settings
    models = ctx.models
    router = APIRouter()

    # ------------------------------------------------------------------ 会话管理
    @router.get("/api/sessions")
    def list_sessions(request: Request) -> list[dict[str, Any]]:
        """会话列表：按最近更新时间倒序的数组。

        分页与标题搜索没有调用方（前端一次拉全部），本批不实现；需要时再在
        本接口加 ``limit`` 参数并同步改前端，不要先造两种返回形态。
        """
        return sessions.list_sessions(ctx.sessions_path(ctx.principal(request)))

    @router.post("/api/sessions")
    def create_session(request: Request) -> dict[str, Any]:
        """新建会话：``thread_id`` 由服务端生成并带 principal 前缀。

        新建后立即裁剪该用户的会话总数：超过 ``agent_session_max_per_user`` 时
        按最后更新时间从早到晚删除，连同检查点与后台命令。
        """
        principal = ctx.principal(request)
        entry = sessions.create_session(
            ctx.sessions_path(principal),
            thread_id=isolation.new_thread_id(principal),
        )
        ctx.enforce_session_cap(principal, keep=str(entry["id"]))
        return entry

    @router.patch("/api/sessions/{thread_id}")
    def rename_session(
        thread_id: str, body: SessionRename, request: Request
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        entry = sessions.rename_session(ctx.sessions_path(principal), thread_id, body.title)
        if entry is None:
            raise HTTPException(status_code=404, detail=NOT_FOUND_MESSAGE)
        return entry

    @router.delete("/api/sessions/{thread_id}")
    def delete_session(thread_id: str, request: Request) -> dict[str, bool]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        removed = sessions.remove_session(ctx.sessions_path(principal), thread_id)
        ctx.purge_session_artifacts(principal, thread_id)
        return {"removed": removed}

    # ------------------------------------------------------------------ 历史恢复
    @router.get("/api/sessions/{thread_id}/messages")
    def session_messages(thread_id: str, request: Request) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        context, config = ctx.context(thread_id, principal)
        # 用该会话实际使用的模型实例读状态：图结构与默认实例一致，取哪个都能读，
        # 但走同一个实例可以避免"挂起判定"在模型切换后落到另一张图上。
        try:
            agent = models.agent_for_thread(thread_id, principal=principal)
        except ModelNotConfiguredError as exc:
            # 还没有可用凭据（首次启动就是这样）：返回空历史 + 说明，而不是 400。
            # 读历史本身不需要模型，但 compiled graph 必须由模型实例装配；把 400
            # 抛给页面只会让"打开应用 → 看到一个报错弹层"，用户不知道先去配模型。
            return {
                "thread_id": thread_id,
                "messages": [],
                "pending_approval": [],
                "pending_questions": [],
                "notice": str(exc),
            }
        state = agent.get_state(config)
        values = getattr(state, "values", None) or {}
        # 历史是库里存量的文本，可能带着旧版本写入的物理路径：序列化时按同一套规则清洗
        messages = serialize_messages(
            values.get("messages") or [],
            root=context.root,
            mode=settings.path_sanitize_mode,
            # 每轮模型 / 输出速度：刷新或切回会话后仍能在气泡底部看到同样的一行
            stats_by_message=turn_stats.stats_by_message(
                ctx.sessions_path(principal), thread_id
            ),
        )
        return {
            "thread_id": thread_id,
            "messages": messages,
            "pending_approval": pending_approval_requests(
                agent,
                config,
                root=context.root,
                mode=settings.path_sanitize_mode,
            ),
            "pending_questions": pending_question_requests(
                agent,
                config,
                root=context.root,
                mode=settings.path_sanitize_mode,
            ),
        }

    return router
