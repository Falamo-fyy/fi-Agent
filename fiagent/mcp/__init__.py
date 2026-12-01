"""MCP 支持：让助手具备开发者配置的外部工具（stdio / Streamable HTTP）。

入口只有一个函数 :func:`start_mcp_runtime`，由 Web 装配层在构建 Agent **之前**
调用（工具的可见性在装配时固化）。

不对外提供的接口：没有任何 HTTP 端点可以增删改 MCP server。配置只来自磁盘上
开发者放置的 JSON 文件，见 :mod:`fiagent.mcp.config` 的说明。

典型配置见仓库根目录的 ``mcp.servers.example.json`` 与 ``docs/mcp.md``。
"""

from __future__ import annotations

from .config import MCPConfigError, MCPServerSpec, load_server_specs
from .constants import MCP_TOOL_PREFIX, is_mcp_tool, qualified_tool_name
from .registry import (
    MCPRuntime,
    approval_required_tools,
    current_runtime,
    describe_mcp,
    reset_runtime,
    start_mcp_runtime,
)

__all__ = [
    "MCPConfigError",
    "MCPRuntime",
    "MCP_TOOL_PREFIX",
    "MCPServerSpec",
    "approval_required_tools",
    "current_runtime",
    "describe_mcp",
    "is_mcp_tool",
    "load_server_specs",
    "qualified_tool_name",
    "reset_runtime",
    "start_mcp_runtime",
]
