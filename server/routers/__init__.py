"""按领域拆分的路由集合。

每个模块只暴露 ``build_router(ctx)``，不持有全局状态；``create_app`` 负责
装配顺序与挂载。
"""

from __future__ import annotations

from fastapi import APIRouter

from server.deps import ServerContext
from server.routers import admin, chat, models, skills
from server.routers import sessions as sessions_router
from server.routers import traces as traces_router
from server.routers import workspace as workspace_router


def build_routers(ctx: ServerContext) -> list[APIRouter]:
    """按原 ``app.py`` 的注册顺序构建路由，保证路径匹配优先级不变。"""
    return [
        admin.build_router(ctx),
        models.build_router(ctx),
        skills.build_router(ctx),
        workspace_router.build_router(ctx),
        sessions_router.build_router(ctx),
        traces_router.build_router(ctx),
        chat.build_router(ctx),
    ]
