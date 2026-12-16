"""Agent 装配层：模型初始化 + 显式 StateGraph 装配。

职责边界：

* 本模块只做**组装**——不含任何工具实现、不含安全规则、不含提示词拼接细节；
* 模型接入只有 :func:`build_model` 一处，模型标识全部来自配置层；
* 编排只有一条链路：:mod:`fiagent.orchestration.graph` 的显式 StateGraph。
"""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from ..config import ModelCredentials, Settings
from .graph import build_graph
from .runtime import RuntimeContext  # noqa: F401 - 对外契约：调用方按此处导入


def build_model(
    settings: Settings,
    model_name: str | None = None,
    *,
    credentials: ModelCredentials | None = None,
    context_length: int | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """构建聊天模型——本项目唯一的模型接入点。

    ``init_chat_model`` 的输入只有模型标识（``provider:model_name``），
    因此更换模型提供方只需要改配置层的 ``model`` 字段与对应 API Key，
    装配代码与所有工具都不需要改动。

    Args:
        settings: 配置对象（提供温度、超时、重试；凭据缺省时也提供 key / base_url）。
        model_name: 模型标识覆盖（前端逐次选择模型时使用）；缺省用 ``settings.model``。
        credentials: 逐模型凭据覆盖（自定义模型）。传入时**完全替代**全局
            ``MODEL_API_KEY`` / ``MODEL_BASE_URL``，字段为空串表示不传该参数、
            由 SDK 用自己的默认值。不传时行为与改造前一致。
        context_length: 自定义模型的上下文窗口（tokens）。非空时写入 LangChain
            的 ``profile.max_input_tokens``，供上下文预算 / 摘要等按比例判断的
            能力读取；``None`` 表示不指定，沿用厂商默认。
        max_tokens: 自定义模型的单次最大输出长度（tokens）。非空时覆盖全局
            ``MODEL_MAX_TOKENS``；``None`` 表示未指定，回退全局配置。
    """
    target = (model_name or settings.model).strip()
    if not target:
        raise ValueError("model 不能为空")
    kwargs: dict[str, Any] = {
        "temperature": settings.model_temperature,
        "timeout": settings.model_timeout,
        "max_retries": settings.model_max_retries,
    }
    effective_max_tokens = max_tokens if max_tokens is not None else settings.model_max_tokens
    if effective_max_tokens is not None:
        # 不配时保持厂商默认：4096 会被扩展思考吃光，导致整轮只有 thinking
        # 块、没有正文（前端表现为"思考完就没回答"）。
        kwargs["max_tokens"] = effective_max_tokens
    if context_length is not None:
        kwargs["profile"] = {"max_input_tokens": context_length}
    if credentials is None:
        if settings.model_api_key is not None:
            kwargs["api_key"] = settings.model_api_key.get_secret_value()
        if settings.model_base_url:
            kwargs["base_url"] = settings.model_base_url
    else:
        if credentials.api_key:
            kwargs["api_key"] = credentials.api_key
        if credentials.base_url:
            kwargs["base_url"] = credentials.base_url
    provider = target.split(":", 1)[0].strip().lower()
    trace_http: Any = None
    if settings.trace_enabled:
        # 延迟导入：trace 关闭时不加载抓取层。
        from ..tracing import http as trace_http_module

        trace_http = trace_http_module
        kwargs.update(trace_http.trace_client_kwargs(provider))
    model = init_chat_model(target, **kwargs)
    if trace_http is not None:
        trace_http.instrument_model(model, provider)
    return model


def build_agent(
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    checkpointer: Any | None = None,
    cache: Any | None = None,
    model_id: str | None = None,
) -> Any:
    """装配并编译 Agent（显式 StateGraph）。

    调用契约：``invoke`` / ``stream(..., config=..., context=...)``、
    ``Command(resume=...)`` 恢复、``get_state(config)``、``stream_mode="messages"``。

    Args:
        settings: 配置对象。
        model: 可选的模型实例；默认按配置构建（测试或特殊场景可显式注入）。
        checkpointer: 可选的 LangGraph checkpointer，用 ``thread_id`` 恢复会话。
        cache: 可选的 LangGraph ``BaseCache`` 后端，仅 ``model`` 节点使用。
        model_id: 实际模型标识，用于构造缓存键。

    Returns:
        编译后的 LangGraph 图（``CompiledStateGraph``）。
    """
    resolved_model = model if model is not None else build_model(settings)
    return build_graph(
        settings,
        model=resolved_model,
        checkpointer=checkpointer,
        cache=cache,
        model_id=model_id,
    )
