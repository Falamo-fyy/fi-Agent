"""LangGraph 节点缓存：键构造与后端工厂。

适用范围：

* 只有 ``model`` 节点允许缓存。``approval`` / ``question``（含 ``interrupt()``）、
  ``tools``（命令执行 / 写文件 / 外部调用）、``prepare``（提示词含会话标识）
  由 :func:`fiagent.orchestration.graph.build_graph` 保持无缓存策略；
* ``CachePolicy.key_func`` 只接收节点输入，取不到 runtime / config / context。
  模型维度由装配期闭包捕获；用户维度由 ``ModelRegistry`` 按
  ``(principal, model_id)`` 隔离缓存实例承担。

后端容量边界：``langgraph 1.2.20`` 的 ``InMemoryCache`` / ``SqliteCache``
都没有条目数上限或淘汰策略，过期项只在读取时惰性删除。因此 TTL 必须配置，
且配置变更 / 模型变更 / 工具清单变更时要调用 ``cache.clear()``。

可观测：:func:`build_cache` 返回
:class:`fiagent.session.cache_observability.ObservedCache` 包装实例，所有后端读写都经它
委托，累计记录命中 / 未命中次数与日志。统计与日志的实现不在本模块。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from langgraph.cache.memory import InMemoryCache
from langgraph.cache.sqlite import SqliteCache

from .cache_observability import ObservedCache
from ..config import Settings
from ..prompts.system import PROMPT_VERSION

__all__ = ["build_cache", "build_cache_key_func"]


def _json_fallback(value: Any) -> Any:
    """把无法直接 JSON 序列化的对象折叠成稳定的类型名 + 文本表示。"""
    return {"__opaque__": type(value).__name__, "value": str(value)}


def _normalize(value: Any) -> Any:
    """递归归一化为 JSON 可序列化结构，字典按 key 排序保证键稳定。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(key): _normalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return _json_fallback(value)


def _tool_call_fingerprint(call: Any) -> dict[str, Any]:
    """工具调用指纹：保留语义字段，丢弃厂商附加字段。"""
    if not isinstance(call, dict):
        return {"__opaque__": str(call)}
    return {
        "name": str(call.get("name", "")),
        "args": _normalize(call.get("args") or {}),
        "id": str(call.get("id", "")),
        "type": str(call.get("type", "")),
    }


def _message_fingerprint(message: Any) -> dict[str, Any]:
    """消息指纹：只保留决定模型输出的字段。

    排除 ``id``、``response_metadata``、``additional_kwargs``、``usage_metadata``
    等由上游每次生成或在重放间不稳定的元数据。默认 ``default_cache_key`` 会把
    整个消息对象 pickle 进去，同一逻辑输入会因这些字段不同而无法命中。
    """
    if isinstance(message, dict):
        raw_type = message.get("type") or message.get("role") or "unknown"
        content = message.get("content", "")
        tool_calls = message.get("tool_calls") or []
        tool_call_id = message.get("tool_call_id")
        name = message.get("name")
    else:
        raw_type = getattr(message, "type", type(message).__name__)
        content = getattr(message, "content", "")
        tool_calls = getattr(message, "tool_calls", None) or []
        tool_call_id = getattr(message, "tool_call_id", None)
        name = getattr(message, "name", None)
    return {
        "type": str(raw_type),
        "content": _normalize(content),
        "tool_calls": [_tool_call_fingerprint(call) for call in tool_calls],
        "tool_call_id": str(tool_call_id) if tool_call_id is not None else None,
        "name": str(name) if name is not None else None,
    }


def _state_fingerprint(state: Any) -> dict[str, Any]:
    """节点输入指纹：显式列出参与键计算的字段。

    ``recovered_from`` 是上一轮错误处理的收尾标记，不参与模型输出判定，排除；
    ``system_prompt`` 已包含可用工具集、工作目录与 thread_id，是提示词维度的
    主输入；``PROMPT_VERSION`` 覆盖静态模板变化。
    """
    if not isinstance(state, dict):
        return {"input": _normalize(state)}
    return {
        "messages": [_message_fingerprint(item) for item in (state.get("messages") or [])],
        "system_prompt": str(state.get("system_prompt") or ""),
        "visible_tools": _normalize(list(state.get("visible_tools") or [])),
    }


def _node_input(*args: Any, **kwargs: Any) -> Any:
    """兼容 LangGraph 两种 key_func 调用形态。

    ``pregel/_algo.py`` 中普通节点走 ``key_func(val)``，任务型调用走
    ``key_func(*args, **kwargs)``。统一折叠成单个输入值。
    """
    if kwargs:
        return dict(kwargs)
    if len(args) == 1:
        return args[0]
    return list(args)


def build_cache_key_func(
    *,
    model_id: str,
    temperature: float,
    prompt_version: str = PROMPT_VERSION,
) -> Callable[..., str]:
    """构造 ``model`` 节点专用的缓存键函数。

    Args:
        model_id: 装配期的模型标识（``provider:model``）。逐模型覆盖时必须传实际 id，
            否则换模型后相同输入会命中旧模型的输出。
        temperature: 采样温度；非 0 时同一输入允许不同输出，仍纳入维度以区分配置。
        prompt_version: 静态提示词模板指纹，模板改动即失效。

    Returns:
        接收节点输入、返回 sha256 十六进制字符串的函数。
    """
    scope = {
        "cache_schema": 1,
        "model_id": model_id,
        "temperature": temperature,
        "prompt_version": prompt_version,
    }

    def key_func(*args: Any, **kwargs: Any) -> str:
        payload = {
            "scope": scope,
            "input": _state_fingerprint(_node_input(*args, **kwargs)),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_fallback,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    return key_func


def build_cache(
    settings: Settings,
    *,
    principal: str = "default",
    model_id: str = "default",
) -> ObservedCache | None:
    """按配置构造缓存后端，并用 :class:`ObservedCache` 包装；未启用时返回 ``None``。

    ``sqlite`` 后端按 ``(principal, model_id)`` 派生独立文件名：``key_func``
    取不到用户维度，若不同用户共用一个文件，相同输入会跨用户共享模型输出。
    ``SqliteCache`` 不会自行创建父目录，此处显式创建。

    Args:
        settings: 配置对象（开关、后端、路径）。
        principal: 用户标识，仅用于派生独立文件名。
        model_id: 模型标识，仅用于派生独立文件名。

    Returns:
        ``ObservedCache`` 实例；调用 ``.stats()`` 可读累计命中统计。
    """
    if not settings.cache_enabled:
        return None
    if settings.cache_backend == "memory":
        return ObservedCache(InMemoryCache())
    if settings.cache_backend == "sqlite":
        base = settings.cache_path.expanduser().resolve()
        suffix = hashlib.sha256(f"{principal}|{model_id}".encode("utf-8")).hexdigest()[:16]
        if base.suffix:
            target = base.with_name(f"{base.stem}-{suffix}{base.suffix}")
        else:
            target = base / f"cache-{suffix}.sqlite"
        target.parent.mkdir(parents=True, exist_ok=True)
        return ObservedCache(SqliteCache(path=str(target)))
    raise ValueError(f"不支持的缓存后端：{settings.cache_backend}")
