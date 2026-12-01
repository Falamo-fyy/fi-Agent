"""重试分类与执行：哪些异常该重试、重试几层、退避多久、怎么重试。

集中一处的原因：``graph`` 的节点重试（由 LangGraph 的 ``RetryPolicy`` 执行）
与工具重试（:mod:`fiagent.orchestration.tool_wrappers`）必须使用同一套判定与
同一份退避逻辑，否则失败行为会漂移，而调用方看不出差异。

三条约束（均有实测依据，见 ``docs/retry-audit.md`` 附录 A）：

* **不使用 ``default_retry_on``**：它只对 ``httpx.HTTPStatusError`` 做 5xx 特判，
  而 ``openai.APIStatusError`` 不是它的子类（实测 MRO 为
  ``APIStatusError → APIError → OpenAIError → Exception``），401/400/413 会被
  当成"其它异常"重试；
* **4xx 一律不重试**：无效 key、参数非法、上下文超长都是确定性失败，
  重试只是把一次失败放大成三次延迟与三次计费；
* **429 只由模型 SDK 重试**：SDK 自身按 ``Retry-After`` 处理限流，节点层再重试
  会让尝试次数相乘。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import cache
from typing import TypeVar

from langchain_core.tools import ToolException
from langgraph.types import RetryPolicy

log = logging.getLogger(__name__)

#: 传输层故障：请求可能未到达，或连接被中途切断。可重试。
TRANSIENT_ERRORS: tuple[type[Exception], ...] = (ConnectionError, TimeoutError)

_T = TypeVar("_T")


class PartialModelOutputError(RuntimeError):
    """流式输出已部分下发后中断：不应重试。

    继承 ``RuntimeError`` 有两个作用：落在默认不可重试集合内；且它是一个明确的
    业务异常，``error_handler`` 可据此走"告知用户已产生部分输出"的补偿分支，
    而不是再次调用模型（再次调用会让前端收到重复文本）。
    """


class RetryableToolError(ConnectionError):
    """工具传输层失败：重试耗尽后转成模型可见消息，不终止整轮。

    普通 ``ConnectionError`` 仍按既有约定向上冒泡（由调用方决定是否终止）；
    本类型是"工具侧已确认属于传输失败"的显式标记。MCP 传输层
    使用它，使模型能看到"已重试仍失败"，而不是整轮对话直接报错。
    """


class RetryableToolTimeout(RetryableToolError, TimeoutError):
    """工具调用超时：同时进入 ``ConnectionError`` 与 ``TimeoutError`` 白名单。"""


def _model_error_types() -> tuple[type[Exception], ...]:
    """模型 SDK 的可重试异常；未安装对应 SDK 时返回空元组。

    只覆盖"请求可能没送达"与"服务端临时故障"两类。刻意不含
    ``RateLimitError``（429 交给 SDK 层）与所有 4xx 状态错误。
    """
    try:
        import openai
    except ImportError:  # pragma: no cover - 未安装 openai 的部署不会走到模型调用
        return ()
    return (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.InternalServerError,
    )


@cache
def model_retry_policy() -> RetryPolicy:
    """模型节点：最多 3 次尝试（即最多 2 次重试），退避合计约 1.5 秒。

    配合 ``MODEL_MAX_RETRIES=1`` 使用：最坏 3 × 2 = 6 次请求，
    总退避 0.5 + 1.0 秒，仍落在 Web 单轮预算之内。
    """
    return RetryPolicy(
        max_attempts=3,
        initial_interval=0.5,
        backoff_factor=2.0,
        max_interval=4.0,
        jitter=True,
        retry_on=(*TRANSIENT_ERRORS, *_model_error_types()),
    )


@cache
def generic_retry_policy() -> RetryPolicy:
    """通用节点：只对传输层故障重试，不假设节点幂等。

    新增节点若需要重试，应显式传入本函数，而不是依赖图级默认值：图级默认会
    同时影响纯计算节点，把一次编程错误变成三次。
    """
    return RetryPolicy(
        max_attempts=3,
        initial_interval=0.5,
        backoff_factor=2.0,
        max_interval=4.0,
        jitter=True,
        retry_on=TRANSIENT_ERRORS,
    )


@cache
def tool_transport_retry_policy() -> RetryPolicy:
    """单个工具调用：最多 2 次尝试，只对传输层故障。

    **刻意不用节点级重试**：``ToolNode`` 一次执行整批 ``tool_calls``，节点级重试
    会让整批从头执行——第 1 个工具已写库成功、第 2 个失败时，重试会把第 1 个
    再执行一次。

    ``ToolException``（业务失败：参数非法、MCP 返回 ``isError=True``）不在
    ``retry_on`` 里，因此不会被重试；它由 ``ToolErrorMiddleware`` 转成模型可见的
    消息，让模型自己纠正参数。
    """
    return RetryPolicy(
        max_attempts=2,
        initial_interval=0.2,
        backoff_factor=2.0,
        max_interval=1.0,
        jitter=True,
        retry_on=TRANSIENT_ERRORS,
    )


def should_retry(policy: RetryPolicy, exc: BaseException) -> bool:
    """按策略的 ``retry_on`` 判定单个异常是否可重试。

    ``RetryPolicy.retry_on`` 允许三种形态：单个异常类型、异常类型序列、
    谓词函数（``default_retry_on`` 就是函数）。三种都要处理——只认其中一种
    会让另一种**静默变成"永不重试"**，这类失败最难排查。

    Args:
        policy: 重试策略。
        exc: 节点或工具抛出的异常。

    Returns:
        是否应当重试。

    Raises:
        TypeError: ``retry_on`` 既不是类型/序列也不是可调用对象（策略被写错）。
    """
    retry_on = policy.retry_on
    if isinstance(retry_on, type) and issubclass(retry_on, BaseException):
        return isinstance(exc, retry_on)
    if isinstance(retry_on, tuple | list):
        return isinstance(exc, tuple(retry_on))
    if callable(retry_on):
        return bool(retry_on(exc))
    raise TypeError(f"RetryPolicy.retry_on 类型不受支持：{type(retry_on).__name__}")


def retry_call(
    action: Callable[[], _T],
    policy: RetryPolicy,
    *,
    describe: str = "操作",
) -> _T:
    """按策略执行 ``action``，失败且可重试时退避重发。

    只负责"同一个动作再执行一次"。**不含**幂等保证——调用方必须先确认重发安全
    （工具侧见 :func:`fiagent.mcp.registry.non_retryable_tools`）。

    Args:
        action: 无参可调用对象；每次重试都会重新调用它。
        policy: 重试策略（次数、退避、白名单）。
        describe: 日志前缀，用于区分"模型调用"与"工具 xxx"。

    Returns:
        ``action`` 的返回值。

    Raises:
        Exception: 不可重试，或尝试次数耗尽时，抛出最后一次的原始异常。
    """
    attempts = max(int(policy.max_attempts), 1)
    interval = policy.initial_interval
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:
            if attempt >= attempts or not should_retry(policy, exc):
                raise
            log.warning("%s第 %d 次失败，%.2fs 后重试：%s", describe, attempt, interval, exc)
            time.sleep(interval)
            interval = min(interval * policy.backoff_factor, policy.max_interval)
    raise AssertionError("不可达：循环必然以 return 或 raise 结束")


def is_business_tool_error(exc: BaseException) -> bool:
    """是否为"工具自述的业务失败"（参数非法、外部服务返回 ``isError``）。

    这类失败重发一次结果不变，应当交给模型改参数，而不是由引擎重试。
    """
    return isinstance(exc, ToolException)
