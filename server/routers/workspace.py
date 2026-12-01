"""工作区抽屉路由：只读浏览当前用户工作目录的文件树与单个文件。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from server import workspace as workspace_service
from server.deps import ServerContext


def build_router(ctx: ServerContext) -> APIRouter:
    settings = ctx.settings
    router = APIRouter()

    # 树与文件读取都走**同一个** ``ctx.space(principal).workspace_root``，
    # 与工具层（RuntimeContext.root）指向同一目录，不存在第二条边界。
    @router.get("/api/workspace/tree")
    def workspace_tree(request: Request) -> dict[str, Any]:
        """当前用户工作目录树：忽略规则 / 深度 / 节点数上限由配置注入。"""
        principal = ctx.principal(request)
        return workspace_service.build_tree(
            ctx.space(principal).workspace_root,
            ignore_dirs=settings.web_workspace_ignore_dirs,
            ignore_globs=settings.web_workspace_ignore_globs,
            max_depth=settings.web_workspace_max_depth,
            max_nodes=settings.web_workspace_max_nodes,
        )

    @router.get("/api/workspace/file")
    def workspace_file(request: Request, path: str = "") -> dict[str, Any]:
        """读取单个文件；越界与被隐藏的文件不会返回任何内容。

        ``binary`` / ``too_large`` 以 200 + ``message`` 返回，由前端展示说明；
        其余异常态映射成 HTTP 错误，便于前端统一走错误提示。
        """
        principal = ctx.principal(request)
        result = workspace_service.read_file(
            path,
            ctx.space(principal).workspace_root,
            ignore_dirs=settings.web_workspace_ignore_dirs,
            ignore_globs=settings.web_workspace_ignore_globs,
            max_bytes=settings.web_workspace_file_max_bytes,
            max_lines=settings.web_workspace_file_max_lines,
        )
        status_by_kind = {"forbidden": 403, "missing": 404, "directory": 400, "error": 500}
        status = status_by_kind.get(result["kind"])
        if status is not None:
            raise HTTPException(status_code=status, detail=result["message"])
        return result

    return router
