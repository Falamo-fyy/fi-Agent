"""工具调用包装链：把横切策略套在 ``ToolNode`` 的每一次工具执行上。

本框架把这些策略统一收敛到工具包装器：每个函数签名都是
``(request, handler) -> ToolMessage``，由 ``graph.build_graph`` 按洋葱层次序组装。

顺序（第一个在最外层）：

1. :func:`reject_rejected_call` —— 被人工拒绝的调用直接回拒绝结果；
2. :func:`answer_answered_call` —— 已回答的提问直接回答案结果；
3. :func:`wrap_cancellation` —— 本轮已中断时剩余工具一律不执行；
4. :func:`make_idempotency_wrapper` —— 求幂等键、写日志、异常附加 note；
5. :func:`make_tool_error_wrapper` —— 可预期异常转成模型可见的错误消息；
6. :func:`make_workspace_paths_wrapper` —— 工具结果里的工作区路径归一化；
7. :func:`make_safety_wrapper` —— 危险命令与越界路径在执行前拦截；
8. :func:`make_tool_retry_wrapper` —— 只重发工具本身，不重复护栏与错误转换。

设计约束：

* **拒绝 / 回答 / 中断一律用 ``ToolMessage`` 表达，不抛异常**：保持
  ``tool_call`` 与 ``tool_result`` 成对，否则下一轮请求会被模型 API 以 400 拒绝；
* 被拒调用**不删除** ``tool_call``：``langchain_anthropic`` 以 ``content`` 里的
  ``tool_use`` block 为准，删字段不删 content 仍会让请求非法；
* 重试放在最内层：只重发工具本体，不重复执行安全判定与错误转换。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.prebuilt.tool_node import ToolCallRequest

from ..config import Settings
from ..guardrails.command_policy import CommandPolicy
from ..guardrails.path_sanitize import SanitizeMode, sanitize_content
from ..guardrails.safety import check_tool_call
from ..orchestration.runtime import idempotency_key_from_runtime, node_attempt_from_runtime
from ..questions import ANSWERED_CALLS_KEY, ASK_USER_TOOL, answers_text_for_call
from ..session.cancellation import TurnCancellation
from ..session.resilience import RetryableToolError, retry_call, tool_transport_retry_policy

log = logging.getLogger(__name__)

#: 状态里存放"被拒绝调用"的键：``{tool_call_id: 拒绝说明文本}``。
REJECTED_CALLS_KEY = "rejected_calls"

#: 中断后跳过工具执行时，写回模型的说明文本。
CANCELLED_TOOL_TEXT = "[cancelled] 本轮已被用户中断，该工具未执行。"

ToolHandler = Callable[[ToolCallRequest], Any]
ToolWrapper = Callable[[ToolCallRequest, ToolHandler], Any]

#: 不可重试名单：静态集合，或每次调用时读取当前运行时的函数。
NonRetryableProvider = frozenset[str] | Callable[[], frozenset[str]]


# --------------------------------------------------------------------------- 纯函数
def rejection_text(tool_name: str, reason: str) -> str:
    """生成回给模型的拒绝说明。"""
    return f"[approval] rejected: 用户拒绝执行 {tool_name}；原因：{reason}"


def rejection_blocked_text(tool_name: str, reason: str) -> str:
    """审批策略阻断时的说明（与人工拒绝区分开，便于排查）。"""
    return f"[approval] blocked: 工具 {tool_name} 未获批准；原因：{reason}"


def rejected_call_message(request: ToolCallRequest) -> ToolMessage | None:
    """该调用被人工拒绝则返回拒绝结果；``None`` 表示放行给真实工具。"""
    call_id = str(request.tool_call.get("id") or "")
    state = getattr(request, "state", None)
    values = state.get(REJECTED_CALLS_KEY) if isinstance(state, dict) else None
    text = values.get(call_id) if isinstance(values, dict) else None
    if text is None:
        return None
    return ToolMessage(
        content=str(text),
        tool_call_id=call_id,
        name=str(request.tool_call.get("name") or "tool"),
        status="error",
    )


def answered_call_message(request: ToolCallRequest) -> ToolMessage | None:
    """已回答的提问短路成答案结果（答案由 ``question`` 节点写入状态）。"""
    call = request.tool_call
    if call.get("name") != ASK_USER_TOOL:
        return None
    call_id = str(call.get("id") or "")
    state = getattr(request, "state", None)
    values = state.get(ANSWERED_CALLS_KEY) if isinstance(state, dict) else None
    text = values.get(call_id) if isinstance(values, dict) else None
    if text is None:
        return None
    return ToolMessage(
        content=str(text),
        tool_call_id=call_id,
        name=ASK_USER_TOOL,
        status="success",
    )


def cancellation_of(request: object) -> TurnCancellation | None:
    """从工具请求里取本轮中断信号（没有则 ``None``）。"""
    runtime = getattr(request, "runtime", None)
    cancellation = getattr(getattr(runtime, "context", None), "cancellation", None)
    return cancellation if isinstance(cancellation, TurnCancellation) else None


def cancelled_tool_message(request: ToolCallRequest) -> ToolMessage | None:
    """已中断则返回"未执行"的工具结果；``None`` 表示放行。"""
    cancellation = cancellation_of(request)
    if cancellation is None or not cancellation.cancelled:
        return None
    return ToolMessage(
        content=CANCELLED_TOOL_TEXT,
        tool_call_id=str(request.tool_call.get("id", "")),
    )


def _root_of(request: ToolCallRequest, settings: Settings) -> Path:
    """本次工具调用的工作目录根。

    优先取运行时上下文里的 ``workspace_root``，取不到才回落到构建期配置。
    """
    context = getattr(getattr(request, "runtime", None), "context", None)
    root = getattr(context, "root", None)
    if isinstance(root, Path):
        return root
    return settings.workspace_root


def _with_content(message: ToolMessage, content: object) -> ToolMessage:
    """返回替换内容后的 ToolMessage（不改原对象，避免污染事件里已引用的实例）。"""
    copy_with_update = getattr(message, "model_copy", None)
    if callable(copy_with_update):
        return copy_with_update(update={"content": content})
    message.content = content
    return message


# --------------------------------------------------------------------------- 包装器
def reject_rejected_call(request: ToolCallRequest, handler: ToolHandler) -> Any:
    """被人工拒绝的调用直接回拒绝结果，不执行真实工具（保证 tool_call 配对）。"""
    message = rejected_call_message(request)
    return handler(request) if message is None else message


def answer_answered_call(request: ToolCallRequest, handler: ToolHandler) -> Any:
    """已回答的提问调用直接回答案结果，不执行 ask_user 工具本体。"""
    message = answered_call_message(request)
    return handler(request) if message is None else message


def wrap_cancellation(request: ToolCallRequest, handler: ToolHandler) -> Any:
    """已中断时不再执行工具，直接返回"未执行"的结果。"""
    message = cancelled_tool_message(request)
    return handler(request) if message is None else message


def make_idempotency_wrapper() -> ToolWrapper:
    """构造幂等键包装器（只观测：日志 + 异常 note，不改变工具行为）。

    键由 ``thread_id | tool_call_id`` 派生，两者都来自 checkpoint 里已有的数据，
    因此重试与跨进程恢复得到同一个键。不在这里注入工具参数：参数形态由各工具
    自己决定，统一注入会污染展示给模型的调用参数。
    """

    def wrapper(request: ToolCallRequest, handler: ToolHandler) -> Any:
        tool_name = str(request.tool_call.get("name", "tool"))
        key = idempotency_key_from_runtime(request.runtime)
        if key is None:
            # 缺 thread_id 或 tool_call_id：不经图直接调用工具（单测、脚本），
            # 没有重试语义，按"无幂等保证"继续。
            log.warning("工具 %s 无幂等键（缺少 thread_id / tool_call_id）", tool_name)
            return handler(request)

        attempt = node_attempt_from_runtime(request.runtime)
        if attempt > 1:
            log.warning("工具 %s 第 %d 次尝试，幂等键=%s", tool_name, attempt, key)
        else:
            log.info("工具 %s 幂等键=%s", tool_name, key)
        try:
            return handler(request)
        except Exception as exc:
            # 用 add_note 附加键而不是包装成新异常：包装会改变异常类型，
            # 进而改变重试判定与冒泡给调用方的错误语义。
            exc.add_note(f"[idempotency] 幂等键={key}（工具 {tool_name}）")
            raise

    return wrapper


def _error_message_of(exc: Exception, tool_name: str) -> str | None:
    """工具异常 → 模型可见的错误消息；返回 ``None`` 表示让异常继续抛出。"""
    if isinstance(exc, ToolException):
        # ToolException 的文案由工具自己撰写，属于面向模型的说明，可安全透出。
        return f"[tool_error] 工具 {tool_name} 执行失败：{exc}"
    if isinstance(exc, FileNotFoundError):
        return f"[tool_error] 工具 {tool_name} 失败：文件或目录不存在。"
    if isinstance(exc, PermissionError):
        return f"[tool_error] 工具 {tool_name} 失败：没有权限访问该路径。"
    return None


def make_tool_error_wrapper() -> ToolWrapper:
    """构造工具错误包装器：可预期异常转成错误消息交给模型自行纠错。"""

    def wrapper(request: ToolCallRequest, handler: ToolHandler) -> Any:
        tool_name = str(request.tool_call.get("name", "tool"))
        try:
            return handler(request)
        except Exception as exc:
            text = _error_message_of(exc, tool_name)
            if text is None:
                raise
            return ToolMessage(
                content=text,
                tool_call_id=str(request.tool_call.get("id", "")),
                name=tool_name,
                status="error",
            )

    return wrapper


def make_workspace_paths_wrapper(settings: Settings) -> ToolWrapper:
    """构造工作区路径归一化包装器。

    工具输出同时流向模型上下文与 SSE 的 ``tool_result`` 事件；在工具边界统一
    清洗后，模型**根本拿不到**物理路径，比提示词里"请求模型不要写"更可靠。
    清洗规则在 :mod:`fiagent.guardrails.path_sanitize`。
    """
    mode = SanitizeMode.parse(getattr(settings, "path_sanitize_mode", None))

    def wrapper(request: ToolCallRequest, handler: ToolHandler) -> Any:
        message = handler(request)
        content = getattr(message, "content", None)
        cleaned = sanitize_content(content, _root_of(request, settings), mode, layer="tool_result")
        if cleaned is content or cleaned == content:
            return message
        return _with_content(message, cleaned)

    return wrapper


def make_safety_wrapper(settings: Settings) -> ToolWrapper:
    """构造安全护栏包装器：命中护栏则返回错误消息，不再执行工具。"""
    policy = CommandPolicy(settings)

    def wrapper(request: ToolCallRequest, handler: ToolHandler) -> Any:
        tool_name = str(request.tool_call.get("name", ""))
        args = request.tool_call.get("args") or {}
        violation = check_tool_call(
            tool_name,
            args,
            _root_of(request, settings),
            settings=settings,
            policy=policy,
        )
        if violation is not None:
            return ToolMessage(
                content=f"[safety] 请求已被安全护栏拦截：{violation}",
                tool_call_id=str(request.tool_call.get("id", "")),
                name=tool_name,
                status="error",
            )
        return handler(request)

    return wrapper


def make_tool_retry_wrapper(non_retryable: NonRetryableProvider) -> ToolWrapper:
    """构造工具重试包装器（最内层：只重发工具本身）。

    为什么不配在节点上：``ToolNode`` 在一个节点内顺序执行整批 ``tool_calls``，
    节点级重试会让整批从头执行——第 1 个工具已经成功、第 2 个失败时，
    重试会把第 1 个再执行一次。

    重试范围只含传输层故障；``ToolException``（业务失败）不在白名单里，
    由 :func:`make_tool_error_wrapper` 转成消息交给模型纠正参数。
    """

    def names() -> frozenset[str]:
        return non_retryable() if callable(non_retryable) else non_retryable

    def wrapper(request: ToolCallRequest, handler: ToolHandler) -> Any:
        name = str(request.tool_call.get("name", "tool"))
        if name in names():
            try:
                return handler(request)
            except RetryableToolError as exc:
                # 明确标记为"工具传输失败"的异常即使不重试也要转成模型可见消息，
                # 否则一次外部服务不可用会终结整轮对话。
                raise ToolException(
                    f"工具 {name} 调用失败（该工具可能产生副作用，未重试）：{exc}"
                ) from exc
        policy = tool_transport_retry_policy()
        try:
            return retry_call(lambda: handler(request), policy, describe=f"工具 {name} ")
        except RetryableToolError as exc:
            raise ToolException(
                f"工具 {name} 调用失败（连接中断或超时，已重试 "
                f"{max(policy.max_attempts - 1, 0)} 次）：{exc}"
            ) from exc

    return wrapper


def compose_wrappers(wrappers: list[ToolWrapper]) -> ToolWrapper | None:
    """把多个包装器串成一条洋葱链（列表第一个在最外层）。"""
    if not wrappers:
        return None
    chain = list(wrappers)

    def wrapped(request: ToolCallRequest, handler: ToolHandler) -> Any:
        def run(index: int, current: ToolCallRequest) -> Any:
            if index >= len(chain):
                return handler(current)
            return chain[index](current, lambda req: run(index + 1, req))

        return run(0, request)

    return wrapped


__all__ = [
    "REJECTED_CALLS_KEY",
    "ToolWrapper",
    "answered_call_message",
    "compose_wrappers",
    "make_idempotency_wrapper",
    "make_safety_wrapper",
    "make_tool_error_wrapper",
    "make_tool_retry_wrapper",
    "make_workspace_paths_wrapper",
    "rejected_call_message",
    "rejection_blocked_text",
    "rejection_text",
    "reject_rejected_call",
    "answer_answered_call",
    "wrap_cancellation",
]
