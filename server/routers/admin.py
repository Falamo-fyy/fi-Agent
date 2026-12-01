"""基础与管理类路由：存活探测、工具清单、MCP 配置。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from fiagent.mcp.config import MCPConfigError
from server import mcp_admin
from server import tools as tool_catalog
from server.deps import ServerContext


def build_router(ctx: ServerContext) -> APIRouter:
    settings = ctx.settings
    router = APIRouter()

    @router.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": settings.model}

    @router.get("/api/tools")
    def list_agent_tools() -> dict[str, Any]:
        """当前 Agent 具备的工具清单（右侧抽屉「工具」面板数据源）。

        与 ``build_agent`` 用同一份注册表和开关判断；动态可见性策略只作说明，
        不在这里按会话状态收窄。清单不含用户数据，因此不区分 principal。
        """
        return tool_catalog.describe_tools(settings)

    # ------------------------------------------------------------ MCP 配置
    # 单用户本地部署，本服务不做角色判断。详见 server/mcp_admin.py 的模块说明。
    @router.get("/api/mcp-servers")
    def get_mcp_servers() -> dict[str, Any]:
        """MCP 配置原文 + 各 server 运行态（管理页面数据源）。"""
        try:
            return mcp_admin.read_config(settings)
        except MCPConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.put("/api/mcp-servers")
    def put_mcp_servers(body: Any = Body(...)) -> dict[str, Any]:
        """校验并保存 MCP 配置，随后热应用（不重启进程）。

        保存失败时返回 400，磁盘与运行时都保持原状——页面据此提示"未生效"。
        """
        try:
            return mcp_admin.save_config(settings, body)
        except MCPConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
