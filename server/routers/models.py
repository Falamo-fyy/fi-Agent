"""模型路由：可用模型清单与按用户隔离的自定义模型配置。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from server.deps import ServerContext
from server.model_profiles import PROVIDERS, InvalidProfileError


class ModelProfilePayload(BaseModel):
    """自定义模型表单；字段的严格校验在 :mod:`server.model_profiles` 完成。"""

    label: str
    provider: str
    model_name: str
    context_length: int | None = None
    max_tokens: int | None = None
    base_url: str = ""
    api_key: str = ""


def build_router(ctx: ServerContext) -> APIRouter:
    models = ctx.models
    profiles = ctx.profiles
    router = APIRouter()

    @router.get("/api/models")
    def list_models(request: Request) -> dict[str, Any]:
        """当前用户的自定义模型清单（下拉框与设置表单数据源）。

        内置模型只在用户还没有任何自定义模型时作为默认项返回，见
        :meth:`ModelRegistry.available`。自定义条目已脱敏：只有 ``has_api_key``，
        不含密钥明文。``providers`` 给出可选的 API 格式，避免前端硬编码
        provider 列表。
        """
        principal = ctx.principal(request)
        return {
            "models": models.available(principal),
            "default": models.default_for(principal),
            "providers": [{"id": key, "label": value} for key, value in PROVIDERS.items()],
        }

    # ------------------------------------------------- 自定义模型（按用户隔离）
    @router.post("/api/model-profiles")
    def create_model_profile(
        body: ModelProfilePayload, request: Request
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        try:
            profile = profiles.create(principal, body.model_dump())
        except InvalidProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return profile.public()

    @router.put("/api/model-profiles/{profile_id}")
    def update_model_profile(
        profile_id: str, body: ModelProfilePayload, request: Request
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        try:
            updated = profiles.update(principal, profile_id, body.model_dump())
        except InvalidProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="自定义模型不存在")
        # 凭据变了，旧 Agent 不能继续复用
        models.evict(principal, profile_id)
        return updated.public()

    @router.delete("/api/model-profiles/{profile_id}")
    def delete_model_profile(profile_id: str, request: Request) -> dict[str, bool]:
        principal = ctx.principal(request)
        removed = profiles.delete(principal, profile_id)
        if not removed:
            raise HTTPException(status_code=404, detail="自定义模型不存在")
        models.evict(principal, profile_id)
        return {"removed": True}

    return router
