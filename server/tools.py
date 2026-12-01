"""工具清单：把 Agent 的工具注册表翻译成前端可展示的 JSON（纯逻辑）。

「当前 Agent 具备的工具」以 :data:`fiagent.tools.TOOL_REGISTRY` 为准，
**启用状态直接取自 :func:`fiagent.tools.get_tools`**——也就是 ``build_agent``
装配时真正拿到的那批工具，不在这里重复一遍 ``TOOL_ENABLE_*`` 判断。

MCP 工具也在同一张注册表里（启动时由 :mod:`fiagent.mcp.registry` 注册），
额外带上 ``source`` / ``server`` / ``approval_required`` 三个字段，
让面板能区分"本仓库实现的工具"和"外部 MCP server 提供的工具"。
清单只展示状态，**不提供任何修改入口**：MCP 配置只能由开发者改磁盘文件。

注意：``tool_policy`` 中间件会在每次模型调用前，按用户意图把可见工具再动态
收窄一次（"看一下 README" 时不会把 shell 暴露给模型）。那是会话级状态，
不属于这份静态清单，面板只用 ``policy_enabled`` 说明这层机制存在。
MCP 工具不受该收窄影响（见该中间件的模块文档）。
"""

from __future__ import annotations

import json
from typing import Any

from fiagent.config import Settings
from fiagent.mcp.registry import current_runtime, describe_mcp
from fiagent.tools import TOOL_REGISTRY, config_key_of, get_tools


def _arg_type(spec: dict[str, Any]) -> str:
    """推断展示用的参数类型：``Optional[T]`` 取 ``T``，避免面板显示成 ``any``。"""
    if spec.get("type"):
        return str(spec["type"])
    for option in spec.get("anyOf") or ():
        if isinstance(option, dict) and option.get("type") and option["type"] != "null":
            return str(option["type"])
    return "any"


def _tool_arg_properties(tool: Any) -> dict[str, Any]:
    """取工具的入参 ``properties``；取不到时返回空字典。

    ``BaseTool.args`` 对 dict 形态的 ``args_schema`` 直接执行
    ``args_schema["properties"]``：外部 MCP server 声明零参工具时给
    ``{"type": "object"}`（无 ``properties``）就会抛 ``KeyError``。
    本模块只做展示，单个工具的 schema 畸形不应该让整个列表接口失败，
    因此异常与"取到非 dict"都退化为"没有参数"。
    """
    try:
        properties = getattr(tool, "args", None) or {}
    except Exception:  # noqa: BLE001 - 外部 schema 形态不可控，展示层不能因此失败
        schema = getattr(tool, "args_schema", None)
        properties = schema.get("properties") if isinstance(schema, dict) else {}
    return properties if isinstance(properties, dict) else {}


def _describe_args(tool: Any) -> list[dict[str, Any]]:
    """把 LangChain 工具的 ``args`` schema 转成稳定的最小结构。

    ``tool.args`` 形如 ``{"path": {"type", "description", "default"?}}``；
    有 ``default`` 即视为可选参数（与 Pydantic 生成的 schema 一致）。
    """
    result: list[dict[str, Any]] = []
    for name, spec in _tool_arg_properties(tool).items():
        if not isinstance(spec, dict):
            continue
        has_default = "default" in spec
        result.append(
            {
                "name": name,
                "type": _arg_type(spec),
                "required": not has_default,
                "description": str(spec.get("description") or ""),
                "default": json.dumps(spec["default"], ensure_ascii=False) if has_default else None,
                "enum": [str(item) for item in spec.get("enum") or []] or None,
            }
        )
    return result


def describe_tools(settings: Settings) -> dict[str, Any]:
    """返回右侧抽屉「工具」面板所需的全部数据。

    Returns:
        ``{tools, total_count, enabled_count, policy_enabled, mcp}``；
        ``tools`` 每项含 ``name / description / enabled / config_key / args``，
        MCP 工具另含 ``source / server / approval_required``。
        未启用的内置工具也返回（``enabled=False``），便于说明能力边界与对应配置项。
    """
    enabled = {tool.name for tool in get_tools(settings)}
    runtime = current_runtime()
    approval_tools = runtime.approval_tools if runtime is not None else frozenset()
    tools: list[dict[str, Any]] = []
    for name, tool in TOOL_REGISTRY.items():
        # 开关名只能从注册表映射取：一个开关可能控制多个工具
        # （一个开关可以同时控制多个工具），
        # 按工具名推导会得到一个 Settings 上不存在的字段。
        flag = config_key_of(name)
        # 来源以注册表的归属为准（唯一真相）：前缀只用于策略豁免，
        # 两处各判一次会在"工具名带前缀但不是 MCP 注册"时给出矛盾结果。
        server = runtime.owner_of(name) if runtime is not None else None
        tools.append(
            {
                "name": name,
                "description": str(getattr(tool, "description", "") or ""),
                "enabled": name in enabled,
                # 未登记开关的新工具默认启用，此时没有对应配置项可展示。
                "config_key": flag.upper() if flag else None,
                "args": _describe_args(tool),
                "source": "mcp" if server else "builtin",
                "server": server,
                "approval_required": name in approval_tools,
            }
        )
    return {
        "tools": tools,
        "total_count": len(tools),
        "enabled_count": len(enabled),
        "policy_enabled": settings.middleware_enable_tool_policy,
        "mcp": describe_mcp(),
    }
