"""MCP 工具的命名约定与识别函数（零依赖，中间件与装配层共用）。

工具名必须带 ``mcp__<server>__<tool>`` 前缀，原因有两条：

* **命名空间隔离**：MCP server 由开发者配置，工具名不受本仓库控制。
  一个叫 ``shell`` 或 ``file_edit`` 的 MCP 工具会与内置工具重名，
  ``TOOL_REGISTRY`` 是"工具名 → 实例"的字典，后注册的会覆盖先注册的，
  等于让外部配置悄悄替换掉本仓库的安全实现。
* **可识别**：``tool_policy`` 中间件按意图关键词收窄可见工具，
  收窄白名单里不可能列出全部 MCP 工具，只能靠前缀把它们整体豁免（见
  :func:`is_mcp_tool`）。

分隔符用双下划线而不是点或冒号：模型在 function calling 中对
``^[a-zA-Z0-9_-]{1,64}$`` 的兼容性最好，点和冒号在部分厂商会被改写。
"""

from __future__ import annotations

import re

#: MCP 工具名前缀。
MCP_TOOL_PREFIX = "mcp__"

#: 工具名总长上限。多数模型厂商对 function name 的限制是 64 字符。
MAX_TOOL_NAME_LENGTH = 64

#: server / tool 单段的字符集与长度约束（拼起来后还要满足总长上限）。
_SEGMENT_MAX_LENGTH = 48

#: 工具名允许的形状。与 ``server`` 段一起拼成最终工具名，两段都受此约束。
_TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,%d}$" % _SEGMENT_MAX_LENGTH)


def is_mcp_tool(name: str) -> bool:
    """判断工具名是否来自 MCP（按前缀判定，不查注册表）。"""
    return name.startswith(MCP_TOOL_PREFIX)


def mcp_server_of(name: str) -> str:
    """从 MCP 工具名里取出 server 名（非 MCP 工具返回空串）。

    工具名形状是 ``mcp__<server>__<tool>``，取中间的 server 段。审批说明
    里用它告诉用户"这是哪个外部服务"，比笼统说"外部工具"更有指向性。

    Args:
        name: 工具名。

    Returns:
        server 名；不是 MCP 工具或名字形状异常时返回空串。
    """
    if not is_mcp_tool(name):
        return ""
    rest = name[len(MCP_TOOL_PREFIX):]
    server, separator, _tool = rest.partition("__")
    if not separator or not server:
        return ""
    return server


def qualified_tool_name(server: str, tool: str) -> str:
    """拼出对外暴露的工具名：``mcp__<server>__<tool>``，总长不超过 64。

    超长时按预算裁剪：前缀 ``mcp__`` 与分隔符 ``__`` 是固定开销，剩余空间由
    server 与 tool 分享（各占一半，谁短谁让位）。裁剪方向刻意不对称：

    * server 保留**前缀**——同一 server 的工具共享这一段，截断后仍能看出归属；
    * tool 保留**尾部**——MCP 工具名多以动作结尾（``..._query`` / ``..._write``），
      尾部比前缀更有区分度。

    已知代价：极端情况下两个工具可能裁出同名，此时后注册者会被
    :func:`fiagent.tools.register_tool` 拒绝并记 error（不会静默覆盖）。

    Args:
        server: MCP server 名（配置里的键）。
        tool: MCP server 声明的工具名。

    Returns:
        总长 ≤ :data:`MAX_TOOL_NAME_LENGTH` 的工具名。
    """
    name = f"{MCP_TOOL_PREFIX}{server}__{tool}"
    if len(name) <= MAX_TOOL_NAME_LENGTH:
        return name
    available = MAX_TOOL_NAME_LENGTH - len(MCP_TOOL_PREFIX) - 2
    server_keep = min(len(server), available // 2)
    tool_keep = max(available - server_keep, 1)
    return f"{MCP_TOOL_PREFIX}{server[:server_keep]}__{tool[-tool_keep:]}"


def valid_segment(value: str) -> bool:
    """server 名 / 工具名是否只含安全字符（供配置校验与工具构造前检查）。"""
    return bool(_TOOL_NAME_PATTERN.match(value))


__all__ = [
    "MCP_TOOL_PREFIX",
    "is_mcp_tool",
    "mcp_server_of",
    "qualified_tool_name",
    "valid_segment",
]
