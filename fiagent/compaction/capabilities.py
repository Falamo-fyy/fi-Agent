"""provider 能力描述：把"这个模型能装多少、支不支持原生压缩"收敛到一处。

业务代码只读 :class:`ProviderCapabilities`，不写 ``if provider == "xxx"``。三个来源
按优先级解析上下文窗口：

1. ``COMPACTION_CONTEXT_WINDOW_TOKENS``：运维显式配置（唯一能覆盖 SDK 的值）；
2. 模型对象的 ``profile["max_input_tokens"]``：LangChain 已知模型的权威值，
   自定义模型则由 ``server.model_profiles`` 的 ``context_length`` 写入同一字段；
3. 都没有 → ``None``（窗口未知，不自动触发，见 :mod:`fiagent.compaction.threshold`）。

**刻意不维护"provider → 窗口"的硬编码表**：同一 provider 下不同模型窗口差别很大
（2k 到 1M），表里填错比不填更危险。缺省值交给 SDK 的 profile，SDK 不认识时由
运维用配置项声明。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: 支持"服务端原生压缩"的 provider 前缀白名单。
#: 目前为空：本项目使用的 chat completions 接口没有原生压缩能力（Anthropic 的
#: context editing / OpenAI Responses 的 server-side compaction 都不在
#: ``langchain.chat_models`` 的通用契约里）。接入时在此登记 provider 前缀，
#: 并实现 :class:`fiagent.compaction.strategy.NativeCompactor` 的调用细节。
NATIVE_COMPACTION_PROVIDERS: frozenset[str] = frozenset()


def provider_of(model_id: str) -> str:
    """从 ``provider:model`` 取出 provider 前缀；裸模型名返回空串。"""
    provider, sep, _name = (model_id or "").partition(":")
    return provider.strip().lower() if sep else ""


def model_profile_of(model: Any) -> dict[str, Any]:
    """安全读取模型对象的 ``profile`` 字典（缺失或类型不对时返回空字典）。"""
    profile = getattr(model, "profile", None)
    return profile if isinstance(profile, dict) else {}


@dataclass(frozen=True)
class ProviderCapabilities:
    """一个模型实例的能力描述。

    Attributes:
        model_id: 模型标识（``provider:model`` 或自定义 id），仅用于日志与事件。
        provider: provider 前缀（小写），用于查原生能力白名单。
        context_window: 输入窗口（token）；``None`` 表示未知。
        native_compaction: 是否支持服务端原生压缩。
    """

    model_id: str
    provider: str
    context_window: int | None
    native_compaction: bool


def resolve_context_window(override: int, model: Any) -> int | None:
    """按优先级解析输入窗口；``override`` 为 0（自动）时读模型 profile。"""
    if override > 0:
        return override
    value = model_profile_of(model).get("max_input_tokens")
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0:
        return int(value)
    return None


def describe_capabilities(model: Any, model_id: str, *, override: int = 0) -> ProviderCapabilities:
    """构造能力描述。

    原生压缩能力按 provider 白名单判定，而不是按"模型名包含某关键字"推断：
    白名单为空时一律 ``False``，由 ``NativeCompactor`` 给出明确的"不支持"错误。
    """
    provider = provider_of(model_id)
    return ProviderCapabilities(
        model_id=model_id,
        provider=provider,
        context_window=resolve_context_window(override, model),
        native_compaction=provider in NATIVE_COMPACTION_PROVIDERS,
    )
