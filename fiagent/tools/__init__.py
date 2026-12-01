"""工具注册表：收集 ``@tool`` 工具，并按配置决定启用哪些。

注册表只做**收集与过滤**，不含任何业务逻辑——每个工具的业务逻辑都在自己的文件里。
新增一个工具的最小步骤：

1. 在本目录下新建文件，编写 ``@tool`` 函数；
2. 在 ``TOOL_REGISTRY`` 中登记一行（可选：再在 ``_ENABLE_FLAGS`` 中登记对应的配置开关）；
3. 若该工具需要特殊的模型可见性策略，在 ``tool_policy`` 中加一条规则。

不需要修改 ``orchestration/factory.py`` / ``main.py``，也不需要改动其它工具。

**运行期注册**：MCP 工具在启动阶段才拿到（需要先与 server 握手），因此提供
:func:`register_tool` / :func:`unregister_tool`。它们只动 ``TOOL_REGISTRY``，
不改 ``_ENABLE_FLAGS``——MCP 工具的启停由各自 server 的 ``enabled`` 决定，
在此处再登记一个开关等于让同一件事有两处真相。
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from ..config import Settings
from .ask_user import ask_user
from .file_edit import file_edit
from .file_view import file_view
from .shell import shell
from .skill_read import skill_read
from .text_search import text_search

__all__ = [
    "TOOL_REGISTRY",
    "ask_user",
    "config_key_of",
    "file_edit",
    "file_view",
    "get_tools",
    "register_tool",
    "shell",
    "skill_read",
    "text_search",
    "unregister_tool",
]

#: 工具注册表：工具名 → 工具实例。顺序即模型默认可见顺序。
TOOL_REGISTRY: dict[str, BaseTool] = {
    "file_view": file_view,
    "text_search": text_search,
    "file_edit": file_edit,
    "shell": shell,
    "skill_read": skill_read,
    # 提问工具不产生副作用：放在末位，不改变既有工具的顺序语义。
    "ask_user": ask_user,
}

#: 工具名 → Settings 中控制其开关的字段名。
_ENABLE_FLAGS: dict[str, str] = {
    "file_view": "tool_enable_file_view",
    "text_search": "tool_enable_text_search",
    "file_edit": "tool_enable_file_edit",
    "shell": "tool_enable_shell",
    "skill_read": "tool_enable_skill_read",
    "ask_user": "tool_enable_ask_user",
}

#: 内置工具名（导入时的快照）。运行期注册的工具不在此集合内，
#: 供「工具来源」判断与测试清理使用。
BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(TOOL_REGISTRY)


def config_key_of(name: str) -> str | None:
    """工具名 → 控制它的 Settings 字段名；未登记开关时返回 ``None``。

    不能按 ``f"tool_enable_{name}"`` 推导：一个开关可能同时控制多个工具，
    推导出来的名字在 ``Settings`` 上不存在，展示层会把它当成"没有配置项"。
    """
    return _ENABLE_FLAGS.get(name)


def register_tool(name: str, tool: BaseTool, *, replace: bool = False) -> None:
    """运行期注册一个工具（目前只有 MCP 加载器使用）。

    Args:
        name: 工具名，必须与 ``tool.name`` 一致。
        tool: 工具实例。
        replace: 是否允许覆盖同名工具。默认不允许——MCP 配置来自外部文件，
            静默覆盖内置工具（例如 ``shell``）会让安全实现被悄悄替换。

    Raises:
        ValueError: 名字不一致，或同名工具已存在且 ``replace=False``。
    """
    if name != tool.name:
        raise ValueError(f"注册名 {name!r} 与工具自报名字 {tool.name!r} 不一致")
    if not replace and name in TOOL_REGISTRY:
        raise ValueError(f"工具名冲突：{name}（已存在同名工具）")
    TOOL_REGISTRY[name] = tool


def unregister_tool(name: str) -> None:
    """移除运行期注册的工具；内置工具不允许移除（静默忽略）。"""
    if name in BUILTIN_TOOL_NAMES:
        return
    TOOL_REGISTRY.pop(name, None)


def get_tools(config: Settings) -> list[BaseTool]:
    """按配置返回启用的工具列表。

    Args:
        config: 配置对象。决定每个工具是否启用。

    Returns:
        启用的工具实例列表；顺序与 :data:`TOOL_REGISTRY` 一致，便于测试断言。
    """
    enabled: list[BaseTool] = []
    for name, tool in TOOL_REGISTRY.items():
        flag = _ENABLE_FLAGS.get(name)
        # 未登记开关的新工具默认启用：新增工具只需在注册表加一行。
        if flag is None or getattr(config, flag, True):
            enabled.append(tool)
    return enabled
