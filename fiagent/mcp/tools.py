"""把 MCP 工具转换成 LangChain 的**同步**工具。

**同步包装的原因**：``langchain-mcp-adapters`` 生成的工具只有 ``coroutine``
（``StructuredTool(coroutine=...)``），本仓库的执行链是同步的（``fiagent.stream``、
``ToolNode`` 同步分支），直接挂上去会在执行时抛
``NotImplementedError: StructuredTool does not support sync invocation``。
因此这里复用官方适配层的 schema 转换结果，但把调用体替换成"投递到事件循环 +
同步等结果"，见 :class:`~agent.mcp.loop.AsyncLoopThread`。

**参数的来源与校验**：``args_schema`` 取 MCP 声明的 ``inputSchema``（JSON Schema），
LangChain 在调用前按它校验模型生成的参数。不做自定义转换的理由是——MCP 工具
schema 由外部 server 决定，可能包含 ``$defs`` / ``anyOf`` / ``oneOf`` 等组合结构，
自己转成 pydantic 模型会在这些边界上失真；官方适配层也是直接把
``inputSchema`` 交给 ``StructuredTool``。

唯一的例外是**顶层结构补全**（:func:`_normalize_input_schema`）：
``langchain_core`` 的 ``BaseTool.args`` 对 dict 形态的 ``args_schema`` 直接执行
``args_schema["properties"]``，缺这个键就抛 ``KeyError``。零参工具只声明
``{"type": "object"}`` 是合法 JSON Schema，但会让 ``.args`` 取不到值——补一个空
``properties`` 不改变校验语义，只是让下游能读到"没有参数"。

**返回值**：MCP 的 ``content`` 是一个内容块数组（文本、图片、资源链接……）。
模型只能读文本，因此非文本块降级为一行说明（例如图片给出 MIME 与 base64 长度），
整体再按字符上限截断——与 ``shell`` 工具的截断口径一致。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp.types import Resource, Tool

from ..session.resilience import RetryableToolError
from ..orchestration.runtime import idempotency_key_from_runtime
from .connection import MCPServerConnection, MCPServerUnavailable
from .constants import qualified_tool_name

#: 工具描述缺失时的兜底文案（模型靠它判断"这个工具能干什么"，不能留空）。
_EMPTY_DESCRIPTION = "（该工具未提供说明）"


class MCPToolTransportError(ToolException, RetryableToolError):
    """MCP 传输失败的工具侧异常。

    同时满足两个约束：直接调用（测试、脚本、无中间件路径）时是
    :class:`ToolException`，可被 ``ToolErrorMiddleware`` 转成模型可见消息；
    经中间件时是 :class:`ConnectionError`，进入可重试白名单。
    """


def _truncate(text: str, limit: int) -> str:
    """按字符上限截断，并在尾部注明原始长度。

    工具返回与资源内容走同一个出口：两处各写一遍截断逻辑时，
    很容易一边加了提示、另一边忘了，模型看到的内容形态就不一致。
    """
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n…（已截断，共 {len(text)} 字符）"


def _render_blocks(result: Any, limit: int) -> str:
    """把 ``CallToolResult`` 渲染成模型可读的文本。

    Args:
        result: :class:`mcp.types.CallToolResult`。
        limit: 字符上限；超出时截断并注明原始长度。

    Returns:
        文本内容；``isError=True`` 时抛 :class:`~langchain_core.tools.ToolException`，
        让 ``ToolErrorMiddleware`` 把它转成模型可见的错误消息（与内置工具一致）。
    """
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(str(getattr(block, "text", "")))
        elif kind in ("image", "audio"):
            size = len(str(getattr(block, "data", "")))
            parts.append(f"[{kind} {getattr(block, 'mimeType', 'unknown')}，base64 {size} 字符，未展开]")
        elif kind == "resource_link":
            parts.append(f"[资源 {getattr(block, 'uri', '')} {getattr(block, 'name', '') or ''}".rstrip() + "]")
        elif kind == "resource":
            resource = getattr(block, "resource", None)
            text = getattr(resource, "text", None)
            if text:
                parts.append(str(text))
            else:
                parts.append(f"[二进制资源 {getattr(resource, 'uri', '')}]")
        else:
            # 未知块类型：序列化后交给模型，仍是可读文本，不至于整条结果丢失
            parts.append(_dump(block))

    if not parts:
        # 新版规范允许只返回 structuredContent（无 content 块）
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))

    text = "\n".join(part for part in parts if part).strip() or "（工具没有返回内容）"
    if getattr(result, "isError", False):
        raise ToolException(_truncate(text, limit))
    return _truncate(text, limit)


def _dump(block: Any) -> str:
    """未知内容块的序列化兜底。"""
    dump = getattr(block, "model_dump_json", None)
    if callable(dump):
        try:
            return str(dump())
        except Exception:  # noqa: BLE001 - 序列化失败不该让工具失败
            pass
    return str(block)


def _inline_root_ref(schema: dict[str, Any]) -> dict[str, Any]:
    """把顶层的本地 ``$ref`` 内联成具体定义。

    顶层写 ``{"$ref": "#/$defs/X", "$defs": {...}}`` 是合法 JSON Schema，
    但 ``properties`` 藏在 ``$defs`` 里，下游按顶层键取值同样会取空。
    只在引用指向本文档内的 ``#/`` 指针时内联；外部引用解析不了，保持原样
    交给下游报错，不在本地猜测。

    合并顺序：被引用定义作为基底，引用处的同级键只补齐基底缺失的键
    （draft 2020-12 允许 ``$ref`` 带同级键，此处不覆盖基底已声明的约束）。
    """
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return schema
    node: Any = schema
    for part in ref[2:].split("/"):
        if not isinstance(node, dict):
            return schema
        node = node.get(part.replace("~1", "/").replace("~0", "~"))
    if not isinstance(node, dict):
        return schema
    merged = dict(node)
    for key, value in schema.items():
        if key != "$ref" and key not in merged:
            merged[key] = value
    return merged


def _normalize_input_schema(schema: Any) -> dict[str, Any]:
    """补全 ``StructuredTool`` 需要的顶层结构：保证 ``properties`` 存在。

    已确认的两种不合规形态（都在真实 server 上出现过）：

    * 零参工具只给 ``{"$schema": ..., "type": "object"}``，不含 ``properties``
      （部分 MCP server 的列举工具即如此）；
    * 顶层用 ``{"$ref": "#/$defs/X"}`` 把参数定义挪进 ``$defs``。

    ``langchain_core.tools.base.BaseTool.args`` 对 dict 形态的 ``args_schema``
    直接取 ``["properties"]``，缺键即 ``KeyError``；``is_single_input`` 也走同一
    属性。补一个空 ``properties`` 与"零参"语义一致：不新增必填字段，
    也不放宽 ``additionalProperties``（原本就没有限制）。
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    normalized = dict(_inline_root_ref(schema))
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


def build_sync_tool(
    server: str,
    mcp_tool: Tool,
    connection: MCPServerConnection,
    *,
    result_max_chars: int = 8000,
) -> BaseTool:
    """构造一个可被同步执行链调用的 LangChain 工具。

    Args:
        server: server 名，用于工具名前缀与描述标注。
        mcp_tool: ``tools/list`` 返回的工具定义。
        connection: 该 server 的长连接（调用时复用同一会话）。
        result_max_chars: 返回文本的字符上限。

    Returns:
        ``name`` 形如 ``mcp__<server>__<tool>`` 的同步工具。

    Note:
        ``args_schema`` 取自 MCP 声明的 ``inputSchema``（完整 JSON Schema），
        经 :func:`_normalize_input_schema` 补齐顶层 ``properties``。
        不要再经过 ``langchain-mcp-adapters``：它的转换结果是
        ``StructuredTool(args_schema=tool.inputSchema, description=tool.description)``，
        对这两个字段是纯 pass-through，而它的工具只带 ``coroutine``——同步执行链
        本来就用不上，为两个字段引入整条依赖链没有收益。
    """
    description = (mcp_tool.description or "").strip() or _EMPTY_DESCRIPTION
    qualified = qualified_tool_name(server, mcp_tool.name)

    def _invoke(runtime: ToolRuntime | None = None, **kwargs: Any) -> str:
        """同步调用：投递到 MCP 事件循环并等待结果。

        ``runtime`` 由 ``ToolNode`` 注入，不进入 ``kwargs``（不进 MCP 参数）；
        不经图的直接调用（测试、脚本）拿不到它，此时退化为"不带幂等键"。
        服务端声明了 ``idempotency_arg`` 时，把由 ``(thread_id, tool_call_id)``
        派生的键一并传出：连接层可能在断线时重发同一次调用，只有服务端认这个键，
        重发才不会是第二次执行。
        """
        arg_name = connection.spec.idempotency_arg
        key = idempotency_key_from_runtime(runtime) if runtime is not None else None
        if arg_name and key is not None:
            kwargs[arg_name] = key
        try:
            result = connection.call_tool(mcp_tool.name, kwargs)
        except RetryableToolError as exc:
            # 同时保留 ToolException（直接调用可读）与 ConnectionError（可重试）；
            # 是否重发由 ToolRetryMiddleware 按工具白名单决定。
            raise MCPToolTransportError(str(exc)) from exc
        except MCPServerUnavailable as exc:
            # 连接不可用（未建连/重连失败/冷却中）不是传输层抖动，直接转工具错误，
            # 避免把"服务没起来"误判成可重试。
            raise ToolException(str(exc)) from exc
        return _render_blocks(result, result_max_chars)

    return StructuredTool(
        name=qualified,
        description=f"[MCP:{server}] {description}",
        args_schema=_normalize_input_schema(mcp_tool.inputSchema),
        func=_invoke,
    )


def _render_resource(result: Any, limit: int) -> str:
    """把 ``ReadResourceResult`` 渲染成模型可读文本。

    资源可能是文本（``TextResourceContents``）或二进制（``BlobResourceContents``）。
    后者降级成一行说明：模型无法解析 base64，原样塞进去只会浪费上下文。
    """
    parts: list[str] = []
    for content in getattr(result, "contents", None) or []:
        text = getattr(content, "text", None)
        if text is not None:
            parts.append(str(text))
            continue
        blob = getattr(content, "blob", None)
        if blob is not None:
            parts.append(
                f"[二进制资源 {getattr(content, 'uri', '')} "
                f"{getattr(content, 'mimeType', 'unknown')}，base64 {len(str(blob))} 字符，未展开]"
            )
            continue
        parts.append(_dump(content))
    text = "\n".join(part for part in parts if part).strip() or "（资源为空）"
    return _truncate(text, limit)


def build_resource_tool(
    server: str,
    connection: MCPServerConnection,
    resources: Sequence[Resource],
    *,
    max_listed: int = 20,
    result_max_chars: int = 8000,
) -> BaseTool:
    """为一个声明了 resources 能力的 server 构造"读取资源"工具。

    为什么包成工具而不是把资源内容预注入上下文：

    * 资源可能有几十个、单个可能很大，预注入会直接吃掉上下文窗口；
    * 模型按需读取才符合"资源"的语义——它是可寻址的数据，不是提示词的一部分。

    可用资源清单写进工具描述（前 ``max_listed`` 条），让模型知道该传什么 URI；
    资源更多时只列前若干条并给总数，避免描述无限增长。

    Args:
        server: server 名。
        connection: 该 server 的连接（读资源时复用同一会话）。
        resources: ``resources/list`` 的结果。
        max_listed: 工具描述里列出的资源条数上限。
        result_max_chars: 返回文本的字符上限。

    Returns:
        名为 ``mcp__<server>__read_resource`` 的同步工具。
    """
    lines: list[str] = []
    for resource in resources[:max_listed]:
        label = resource.name or resource.uri
        description = (resource.description or "").strip()
        mime = f"，{resource.mimeType}" if resource.mimeType else ""
        suffix = f"：{description}" if description else ""
        lines.append(f"- {resource.uri}（{label}{mime}）{suffix}")
    if len(resources) > max_listed:
        lines.append(f"- …共 {len(resources)} 个资源，其余未列出")

    description = (
        f"[MCP:{server}] 读取外部服务提供的资源内容。\n"
        f"可用资源：\n" + ("\n".join(lines) if lines else "- （服务未声明资源清单）")
    )
    qualified = qualified_tool_name(server, "read_resource")

    def _invoke(uri: str) -> str:
        """同步读取：投递到 MCP 事件循环并等待结果。"""
        try:
            result = connection.read_resource(uri)
        except RetryableToolError as exc:
            raise MCPToolTransportError(str(exc)) from exc
        except MCPServerUnavailable as exc:
            raise ToolException(str(exc)) from exc
        return _render_resource(result, result_max_chars)

    return StructuredTool(
        name=qualified,
        description=description,
        args_schema={
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "资源的 URI，取值见本工具说明中的清单",
                }
            },
            "required": ["uri"],
        },
        func=_invoke,
    )


__all__ = ["build_resource_tool", "build_sync_tool"]
