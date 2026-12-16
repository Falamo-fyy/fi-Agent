"""压缩策略接口与内置实现。

新增一种策略只需要两步：实现 :class:`Compactor` 并在类上标注 ``name``，
然后用 :func:`register_compactor` 注册。调用方（:class:`fiagent.compaction.service`）
只按配置里的名字取实例，不认识具体实现。

内置两种：

* ``summary``：把会话交给一个不带工具的模型，按模板产出摘要（默认）；
* ``native``：交给 provider 的服务端压缩能力。当前白名单为空
  （见 :data:`fiagent.compaction.capabilities.NATIVE_COMPACTION_PROVIDERS`），
  选中它会得到明确的 ``provider_unsupported``，而不是静默退回 summary——
  静默退回会让"配了 native 却在付费调用摘要模型"这件事无人发现。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

from ..orchestration.messages import text_of
from .capabilities import ProviderCapabilities
from .constants import TranscriptLevel
from .errors import CompactionError, ProviderUnsupported, RequestTooLong
from .overflow import is_context_overflow

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompactionRequest:
    """一次压缩请求。

    Attributes:
        model: 执行摘要的模型实例（**未绑定工具**，压缩请求不携带工具定义）。
        messages: 待压缩的历史。首次压缩是完整会话原样，降级后是文本记录。
        prompt: 追加在末尾的模板提示词。
        incremental: 是否为"合并已有 checkpoint"的增量压缩。
        level: 本次使用的保真级别（``FULL`` 表示原始消息结构）。
        budget_tokens: 本次请求的目标预算；``None`` 表示不设目标。
        capabilities: 模型能力描述（策略据此判断自身是否可用）。
    """

    model: BaseChatModel
    messages: list[BaseMessage]
    prompt: str
    incremental: bool
    level: TranscriptLevel = TranscriptLevel.FULL
    budget_tokens: int | None = None
    capabilities: ProviderCapabilities | None = None
    #: 轨迹 callback；非空时摘要调用复用同一组回调，并打上压缩标签。
    callbacks: list[Any] | None = None


@runtime_checkable
class Compactor(Protocol):
    """压缩策略接口。

    ``name`` 是配置里选中的标识；``available`` 让策略自己声明能力前提；
    ``compact`` 返回摘要正文（未经模板校验，校验由服务层统一做）。
    """

    name: str

    def available(self, capabilities: ProviderCapabilities | None) -> bool:
        """当前模型是否支持该策略。"""
        ...

    def compact(self, request: CompactionRequest) -> str:
        """执行压缩，返回摘要正文。"""
        ...


class SummaryCompactor:
    """摘要策略：一次不带工具的模型调用。"""

    name = "summary"

    def available(self, capabilities: ProviderCapabilities | None) -> bool:
        """任何 chat 模型都可用。"""
        return True

    def compact(self, request: CompactionRequest) -> str:
        """把历史与提示词一起发出，返回模型正文。

        Raises:
            RequestTooLong: provider 以"输入过长"拒绝（由服务层缩比降级）。
            CompactionError: 其它调用失败（鉴权、网络、空回复）。
        """
        payload: list[BaseMessage] = [*request.messages, HumanMessage(content=request.prompt)]
        try:
            config = None
            if request.callbacks:
                # 压缩摘要调用复用同一组 Trace callback，标记为 compaction 以便单独归类。
                config = {"callbacks": request.callbacks, "tags": ["trace_compaction"]}
            response = request.model.invoke(payload, config=config)
        except Exception as exc:  # noqa: BLE001 - 统一归类后再抛，便于调用方分类处置
            if is_context_overflow(exc):
                raise RequestTooLong(f"压缩请求超过模型窗口：{type(exc).__name__}") from exc
            raise CompactionError(
                f"摘要模型调用失败：{type(exc).__name__}: {exc}"
            ) from exc
        content = text_of(response).strip()
        if not content:
            raise CompactionError("摘要模型返回空内容")
        return content


class NativeCompactor:
    """原生压缩策略：能力由 provider 声明，当前未接入任何 provider。"""

    name = "native"

    def available(self, capabilities: ProviderCapabilities | None) -> bool:
        """只有能力描述显式声明 ``native_compaction`` 时才可用。"""
        return bool(capabilities and capabilities.native_compaction)

    def compact(self, request: CompactionRequest) -> str:
        """未接入时直接报错，不静默退回摘要策略。"""
        raise ProviderUnsupported(
            "当前模型不支持服务端原生压缩；请把 COMPACTION_STRATEGY 改为 summary"
        )


#: 策略注册表：name → 无参构造函数。
#: 只放无状态实现，实例在每次装配时创建，避免跨请求共享模型客户端。
_FACTORIES: dict[str, Callable[[], Compactor]] = {}


def register_compactor(factory: Callable[[], Compactor]) -> Callable[[], Compactor]:
    """注册一个策略工厂（可作装饰器使用）。"""
    name = getattr(factory, "name", "") or getattr(factory, "__name__", "")
    if not name:
        raise ValueError("压缩策略工厂必须提供 name")
    _FACTORIES[name] = factory
    return factory


def registered_compactors() -> list[str]:
    """已注册的策略名（配置校验与文档生成用）。"""
    return sorted(_FACTORIES)


def get_compactor(name: str) -> Compactor:
    """按名字取策略实例；未知名字回退 ``summary`` 并记 warning。

    配置层已经把非法值收敛为 ``summary``，这里是第二道防线：直接构造服务
    （测试、脚本）时传错名字不应导致对话失败。
    """
    factory = _FACTORIES.get((name or "").strip())
    if factory is None:
        log.warning("未知的压缩策略 %r，回退 summary；可选：%s", name, registered_compactors())
        factory = _FACTORIES["summary"]
    return factory()


register_compactor(SummaryCompactor)
register_compactor(NativeCompactor)
