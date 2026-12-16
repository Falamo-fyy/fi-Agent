"""显式 LangGraph 编排：本框架唯一的 Agent 调用循环。

本模块用 ``StateGraph`` 显式声明状态、节点与条件边。图结构::

    START → prepare → model ─┬─ 无 tool_calls ────────────→ END
                             ├─ 含 ask_user → question ───┬→ approval → tools
                             │                            ├→ tools → prepare（循环）
                             │                            └→ END
                             ├─ 命中审批策略 → approval ──┬→ tools → prepare（循环）
                             │                            └→ END（全部被拒）
                             └─ 其余 tool_calls ──────────→ tools → prepare（循环）

节点职责：

* ``prepare``：按消息历史计算模型可见工具集，组装系统提示词；
* ``model``：绑定收窄后的工具并调用模型；模型支持流式时逐块累积，
  保持 ``stream_mode="messages"`` 的 ``AIMessageChunk`` 事件契约；
* ``question``：``ask_user`` 调用在工具执行前 ``interrupt()``，恢复后把答案记入
  ``answered_calls``，由工具节点短路成 ``ToolMessage``；
* ``approval``：对命中"需授权"策略的工具调用执行 ``interrupt()``，
  恢复后按决策保留调用或生成拒绝用的 ``ToolMessage``；
* ``tools``：``ToolNode`` 执行工具，按 :mod:`fiagent.orchestration.tool_wrappers`
  的顺序套用安全护栏、错误转换、重试等包装器。

设计约束：

* ``context_schema=RuntimeContext`` 保留 ``ToolRuntime.context`` 注入——
  ``ToolNode`` 从 ``runtime.context`` 构造 ``ToolRuntime``，工具依赖它取配置；
* 中断载荷（``action_requests``）与决策结构（``decisions``）沿用
  :mod:`fiagent.guardrails.approval`，CLI 与 SSE 审批链路共用同一套结构；
* 状态里只放可序列化数据（工具名列表、提示词文本），工具实例由闭包持有。
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, interrupt

from ..compaction.view import compacted_view
from ..config import Settings
from ..guardrails.approval import describe_call as describe_approval_call
from ..guardrails.approval import needs_approval as approval_needed
from ..guardrails.command_policy import CommandPolicy
from ..mcp.registry import non_retryable_tools
from ..prompts.system import build_system_prompt
from ..questions import (
    ANSWERED_CALLS_KEY,
    ASK_USER_TOOL,
    QUESTION_REQUESTS_KEY,
    answers_text_for_call,
    build_question_payload,
)
from ..session.cache import build_cache_key_func
from ..session.cancellation import TurnCancelled
from ..session.resilience import PartialModelOutputError, model_retry_policy
from ..tools import get_tools
from .message_repair import repair_tool_call_pairs
from .runtime import RuntimeContext
from .tool_policy import select_visible_tools
from .tool_wrappers import (
    REJECTED_CALLS_KEY,
    ToolWrapper,
    answer_answered_call,
    compose_wrappers,
    make_idempotency_wrapper,
    make_safety_wrapper,
    make_tool_error_wrapper,
    make_tool_retry_wrapper,
    make_workspace_paths_wrapper,
    reject_rejected_call,
    rejection_text,
    wrap_cancellation,
)

NODE_PREPARE = "prepare"
NODE_MODEL = "model"
NODE_QUESTION = "question"
NODE_APPROVAL = "approval"
NODE_TOOLS = "tools"


class OrchestrationState(TypedDict):
    """显式图的状态：消息历史 + 每次模型调用前的策略结果。

    ``visible_tools`` / ``system_prompt`` 都是可序列化的值，checkpoint
    落盘时不依赖工具实例或模型客户端。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    visible_tools: list[str]
    system_prompt: str
    #: 最近一次通过 error_handler 补偿的节点名；正常结束时不存在该键。
    recovered_from: str | None
    #: 本轮被人工拒绝的调用（``tool_call_id → 拒绝说明``）；由 ``approval`` 写入、
    #: ``prepare`` 清空，工具节点据此短路，不执行真实工具。
    rejected_calls: dict[str, str]
    #: 本轮已回答的 ``ask_user`` 调用（``tool_call_id → 答案文本``）；由
    #: ``question`` 写入、``prepare`` 清空，工具节点据此生成答案结果。
    answered_calls: dict[str, str]


# --------------------------------------------------------------------------- 纯函数
def _context_of(runtime: Any, settings: Settings) -> RuntimeContext:
    """取运行时上下文；未注入时回落到默认上下文。"""
    context = getattr(runtime, "context", None)
    return context if isinstance(context, RuntimeContext) else RuntimeContext(settings=settings)


def _tool_schema(tool: BaseTool) -> dict[str, Any]:
    """把工具收敛成可 JSON 化的 Schema 快照（轨迹页展示工具目录用）。"""
    schema = getattr(tool, "args_schema", None)
    parameters: Any = {}
    if schema is not None:
        try:
            parameters = schema.model_json_schema()
        except Exception:
            parameters = {}
    if not parameters:
        parameters = getattr(tool, "args", {}) or {}
    return {
        "name": str(getattr(tool, "name", "") or ""),
        "description": str(getattr(tool, "description", "") or ""),
        "parameters": parameters,
    }


def note_trace_tools(context: RuntimeContext, tools: list[BaseTool]) -> None:
    """把本轮最终可见工具 Schema 投递给上下文里的 trace callbacks。

    LangChain 的 ``on_chat_model_start`` 不保证在 ``invocation_params`` 里带
    bound tools；在模型调用前显式投递，保证轨迹记录的是 Schema 收窄后的集合。
    """
    callbacks = getattr(context, "trace_callbacks", None) or []
    if not callbacks:
        return
    schemas = [_tool_schema(tool) for tool in tools]
    for callback in callbacks:
        note = getattr(callback, "note_tools", None)
        if callable(note):
            note(schemas)


def _last_ai_message(state: OrchestrationState) -> AIMessage | None:
    """取状态里最后一条 AI 消息（条件路由与审批都基于它）。"""
    for message in reversed(state.get("messages") or []):
        if isinstance(message, AIMessage):
            return message
    return None


def _as_ai_message(message: AnyMessage) -> AIMessage:
    """把流式累积出的 chunk 收敛成完整的 ``AIMessage`` 再写入状态。

    ``usage_metadata`` 必须一并带回：它是"最近一次实测 prompt tokens"的唯一来源，
    上下文压缩的阈值判定依赖它（见 :mod:`fiagent.session.tokens`）。丢了它，
    压缩链路的 token 统计只能按字符估算。
    """
    if isinstance(message, AIMessage) and not isinstance(message, AIMessageChunk):
        return message
    return AIMessage(
        content=message.content,
        tool_calls=list(getattr(message, "tool_calls", None) or []),
        id=getattr(message, "id", None),
        additional_kwargs=dict(getattr(message, "additional_kwargs", None) or {}),
        response_metadata=dict(getattr(message, "response_metadata", None) or {}),
        usage_metadata=getattr(message, "usage_metadata", None),
    )


def _supports_streaming(model: BaseChatModel) -> bool:
    """模型是否实现了真正的流式输出。

    假模型（``ScriptedChatModel``）走 ``BaseChatModel`` 的默认 ``_stream``，
    一次性返回整条消息；此时用 ``invoke``，避免 chunk 合并丢失 ``tool_calls``。
    """
    return type(model)._stream is not BaseChatModel._stream


# --------------------------------------------------------------------------- 装配
def build_graph(
    settings: Settings,
    *,
    model: BaseChatModel,
    checkpointer: Any | None = None,
    cache: Any | None = None,
    model_id: str | None = None,
) -> Any:
    """构建并编译显式 StateGraph。

    Args:
        settings: 配置对象（策略开关、工具开关、工作目录）。
        model: 聊天模型实例；由 :func:`fiagent.orchestration.factory.build_agent`
            统一构造后传入，避免本模块反向依赖装配层。
        checkpointer: 可选的 LangGraph checkpointer，用 ``thread_id`` 恢复会话。
        cache: 可选的 LangGraph ``BaseCache`` 后端。为 ``None`` 时不挂任何缓存策略，
            图的行为与未接入缓存前完全一致。
        model_id: 实际使用的模型标识。逐模型覆盖时必须传入，否则缓存键会用默认
            模型标识，换模型后相同输入可能命中旧模型输出。缺省回落到 ``settings.model``。

    Returns:
        ``CompiledStateGraph``；节点集合见模块常量 ``NODE_*``。
    """
    tools: list[BaseTool] = get_tools(settings)
    policy = CommandPolicy(settings)
    streaming = _supports_streaming(model)

    def needs_approval(call: dict[str, Any]) -> bool:
        """工具调用是否命中"需授权"策略（与 CLI / Web 审批链路共用同一判定）。"""
        return approval_needed(call.get("name", ""), call.get("args") or {}, policy)

    # 到达审批节点后只需决定文案形状：外部工具与 shell 各自一句"为什么"，
    # 具体调什么由 name/args 承载（界面单独渲染，不在说明里重复）。
    def describe_call(call: dict[str, Any]) -> str:
        """审批说明：与 CLI / Web 共用同一函数，保证各处文案一致。"""
        return describe_approval_call(call)

    # ------------------------------------------------------------------ 节点
    def prepare(state: OrchestrationState, runtime: Runtime[RuntimeContext]) -> dict[str, Any]:
        """计算可见工具集与系统提示词（每次进入模型节点前重算）。

        同时把 ``recovered_from`` 重置为空：它是**本轮**的收尾标记，而状态是
        会话级（随 checkpoint 持久化）。不重置的话，某个会话失败过一次之后，
        后续每一轮的 ``done`` 事件都会带上上一轮留下的节点名，把正常收尾误报成
        "本轮失败"。``prepare`` 是本轮的第一个节点，每轮必然执行（含工具循环）。
        """
        context = _context_of(runtime, settings)
        # 压缩后的历史只保留 checkpoint 及其后的消息：意图收窄与模型实际看到的
        # 视图必须一致，否则工具可见性会按"模型看不到的旧历史"来决定。
        visible_messages = compacted_view(state["messages"])
        visible = tools
        if settings.middleware_enable_tool_policy:
            selected = select_visible_tools(visible_messages, tools)
            if selected is not None:
                visible = selected
        if settings.middleware_enable_context:
            prompt = build_system_prompt(
                settings,
                {
                    "tools": [tool.name for tool in visible],
                    "cwd": str(context.root),
                    "thread_id": context.thread_id,
                },
            )
        else:
            prompt = build_system_prompt(settings)
        return {
            "visible_tools": [tool.name for tool in visible],
            "system_prompt": prompt,
            "recovered_from": None,
            # 拒绝 / 回答标记只在本轮审批 → 工具之间有效；回到 prepare 说明这一轮
            # 已经走完（工具执行完或新的一轮开始），必须清空。
            "rejected_calls": {},
            "answered_calls": {},
        }

    def call_model(state: OrchestrationState, runtime: Runtime[RuntimeContext]) -> dict[str, Any]:
        """绑定收窄后的工具并调用模型，返回一条完整 AI 消息。

        流式模式下 token 已经逐块下发给前端，此时整段重试会让用户看到重复文本。
        因此异常分两种处理：尚未产出任何 chunk → 原样抛出，交给节点 ``retry_policy``
        重试；已产出 chunk → 抛 :class:`PartialModelOutputError`（不可重试），
        由 ``error_handler`` 走"停止并告知"。

        发请求前先修复工具调用配对：中断留下的"只有 tool_call、没有 tool_result"
        会让 Anthropic 返回 400（2013），而坏消息已在 checkpoint 里，不修则每轮都失败。

        用户中断由 :class:`fiagent.session.cancellation.TurnCancellation` 协作式传播：
        每次取块前检查一次，已取消就抛 :class:`TurnCancelled`，由 ``recover`` 直接收尾。
        """
        context = _context_of(runtime, settings)
        cancellation = context.cancellation
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        names = state.get("visible_tools")
        if names is None:
            names = [tool.name for tool in tools]
        visible = [tool for tool in tools if tool.name in names]
        note_trace_tools(context, visible)
        bound = model.bind_tools(visible) if visible else model
        messages: list[BaseMessage] = [
            SystemMessage(content=state.get("system_prompt") or build_system_prompt(settings)),
            *repair_tool_call_pairs(compacted_view(state["messages"])),
        ]
        if not streaming:
            return {"messages": [bound.invoke(messages)]}

        chunks: list[AnyMessage] = []
        try:
            for chunk in bound.stream(messages):
                if cancellation is not None:
                    cancellation.raise_if_cancelled()
                chunks.append(chunk)
        except TurnCancelled:
            raise
        except Exception as exc:
            if chunks:
                raise PartialModelOutputError(
                    f"模型流式输出在第 {len(chunks)} 块后中断：{type(exc).__name__}: {exc}"
                ) from exc
            raise
        if not chunks:
            return {"messages": []}
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk
        return {"messages": [_as_ai_message(merged)]}

    def question(state: OrchestrationState, runtime: Runtime[RuntimeContext]) -> dict[str, Any]:
        """在工具执行前挂起提问；恢复后只记答案，工具节点统一产出 ``ToolMessage``。

        不在本节点直接写 ``ToolMessage``：同一批调用随后仍会进 ``tools`` 节点，
        在那里再写一条同 ``tool_call_id`` 的结果会让模型 API 拒绝整轮请求。
        与 ``rejected_calls`` 同构，答案文本由工具节点的包装器短路返回。
        """
        last = _last_ai_message(state)
        calls = [
            call
            for call in (list(last.tool_calls or []) if last else [])
            if call.get("name") == ASK_USER_TOOL
        ]
        if not calls:
            return {ANSWERED_CALLS_KEY: {}}
        payload = build_question_payload(
            [
                {
                    "tool_call_id": str(call.get("id") or ""),
                    "args": call.get("args") or {},
                }
                for call in calls
            ]
        )
        resume = interrupt(payload)
        value: dict[str, Any] = resume if isinstance(resume, dict) else {}
        requests = payload[QUESTION_REQUESTS_KEY]
        return {
            ANSWERED_CALLS_KEY: {
                str(call.get("id") or ""): answers_text_for_call(
                    requests, value, str(call.get("id") or "")
                )
                for call in calls
            }
        }

    def approval(state: OrchestrationState, runtime: Runtime[RuntimeContext]) -> dict[str, Any]:
        """挂起危险操作；恢复后**保留全部 tool_call**，被拒调用只补拒绝结果。

        中断载荷与 :func:`fiagent.guardrails.approval.build_decisions` 的结构一致
        （``{"decisions": [{"type": "approve" | "reject", ...}]}``）。
        节点在恢复时会被重放，因此这里只依赖 state 做纯计算。

        这里**不改写** AI 消息：模型发出的 ``tool_use`` 块同时存在于
        ``tool_calls`` 字段与 ``content``（流式回包是原始 block 列表），
        ``langchain_anthropic`` 生成请求时以 ``content`` 为准。若把被拒调用从
        ``tool_calls`` 里删掉而 ``content`` 原样保留，请求里仍有 ``tool_use``，
        但下一条 user 消息里少了对应 ``tool_result``，Anthropic 会以 400
        ``tool call result does not follow tool call``（2013）拒绝整轮请求，
        且坏历史随 checkpoint 持久化，之后每轮都失败。
        因此被拒调用一律保留，拒绝说明通过 :func:`rejected_call_message`
        在工具节点短路成 ``ToolMessage``。
        """
        source = _last_ai_message(state)
        if source is None:
            return {"messages": []}
        calls = list(source.tool_calls or [])
        flagged_indices = [index for index, call in enumerate(calls) if needs_approval(call)]
        if not flagged_indices:
            return {"messages": []}

        action_requests = [
            {
                "name": calls[index].get("name", "tool"),
                "args": calls[index].get("args", {}) or {},
                "description": describe_call(calls[index]),
            }
            for index in flagged_indices
        ]
        payload = {
            "action_requests": action_requests,
            "review_configs": [
                {"action_name": request["name"], "allowed_decisions": ["approve", "reject"]}
                for request in action_requests
            ],
        }
        response = interrupt(payload)
        decisions = response.get("decisions", []) if isinstance(response, dict) else []
        if len(decisions) != len(flagged_indices):
            raise ValueError(
                f"人工决策数量 ({len(decisions)}) 与待审批调用数量 ({len(flagged_indices)}) 不一致。"
            )

        by_index = dict(zip(flagged_indices, decisions, strict=True))
        rejected: list[ToolMessage] = []
        rejected_calls: dict[str, str] = {}
        for index in flagged_indices:
            call = calls[index]
            decision = by_index[index]
            kind = decision.get("type") if isinstance(decision, dict) else None
            if kind in ("reject", "respond"):
                reason = str(decision.get("message") or "用户拒绝了该操作")
                text = rejection_text(str(call.get("name", "tool")), reason)
                call_id = str(call.get("id", ""))
                rejected_calls[call_id] = text
                rejected.append(
                    ToolMessage(
                        content=text,
                        tool_call_id=call_id,
                        name=str(call.get("name", "tool")),
                        status="error",
                    )
                )
            elif kind != "approve":
                raise ValueError(f"不支持的人工决策类型：{kind!r}")

        # 只要还有一个调用要真正执行，本轮就会进工具节点；那里按调用顺序统一产出
        # 结果（被拒的由包装器短路）。此时这里再写一遍拒绝消息，同一个
        # ``tool_call_id`` 会出现两条 tool_result，请求同样非法。
        if any(str(call.get("id", "")) not in rejected_calls for call in calls):
            return {"rejected_calls": rejected_calls}
        # 全部被拒：不走工具节点，拒绝结果必须在这里写下，否则 tool_use 悬空。
        return {"messages": [*rejected], "rejected_calls": rejected_calls}

    # ------------------------------------------------------------------ 条件边
    def route_after_model(state: OrchestrationState) -> str:
        """模型输出后：无工具调用则结束；含 ask_user 先提问；命中审批再授权。"""
        last = _last_ai_message(state)
        calls = list(last.tool_calls or []) if last else []
        if not calls:
            return END
        # 提问优先于审批：答案常常决定后续工具的参数，且提问不产生副作用。
        if any(call.get("name") == ASK_USER_TOOL for call in calls):
            return NODE_QUESTION
        if settings.middleware_enable_approval and any(needs_approval(call) for call in calls):
            return NODE_APPROVAL
        return NODE_TOOLS

    def route_after_question(state: OrchestrationState) -> str:
        """回答后仍要进工具节点：答案的 ``ToolMessage`` 在那里统一产出。"""
        last = _last_ai_message(state)
        calls = list(last.tool_calls or []) if last else []
        if not calls:
            return END
        if settings.middleware_enable_approval and any(needs_approval(call) for call in calls):
            return NODE_APPROVAL
        return NODE_TOOLS

    def route_after_approval(state: OrchestrationState) -> str:
        """审批后只要还有未被拒绝的调用就进工具节点，全部被拒则本轮结束。

        已回答的 ``ask_user`` 调用也算"仍要走工具节点"：它的结果同样由工具节点
        短路生成，若这里直接 END，对应的 tool_call 会没有配对的 tool_result。
        """
        last = _last_ai_message(state)
        calls = list(last.tool_calls or []) if last else []
        rejected = state.get(REJECTED_CALLS_KEY) or {}
        answered = state.get(ANSWERED_CALLS_KEY) or {}
        runnable = [
            call
            for call in calls
            if str(call.get("id") or "") not in rejected
            or str(call.get("id") or "") in answered
        ]
        return NODE_TOOLS if runnable else END

    # ------------------------------------------------------------------ 补偿
    def recover(state: OrchestrationState, error: NodeError) -> Command:
        """重试耗尽后的补偿入口：记录失败节点并给出可读收尾。

        本框架没有支付 / 发信类的业务回滚动作，因此补偿的语义是"停止继续执行 +
        明确告知失败节点与原因"，不是提交反向事务。若将来接入真实交易类工具，
        回滚动作应在此处追加。

        用户主动中断不是失败：``TurnCancelled`` 只结束本轮，不写 ``[recover]`` 消息
        （否则会污染历史，让下一次正常提问看到一条假的失败说明）。

        注意两点：写入的是 ``AIMessage`` 而不是 ``ToolMessage``——后者必须对应一条
        前序 ``tool_calls``，否则下一轮请求会被模型 API 拒绝；本节点也不做任何 I/O
        （``error_handler`` 节点不继承 ``error_handler``，抛出即终止整个 run）。
        """
        failed = str(getattr(error, "node", "unknown"))
        reason = getattr(error, "error", None)
        if isinstance(reason, TurnCancelled):
            return Command(goto=END)
        detail = f"{type(reason).__name__}: {reason}" if reason is not None else "未知原因"
        note = AIMessage(content=f"[recover] 节点 {failed} 重试后仍失败，本轮已停止。{detail}")
        return Command(update={"messages": [note], "recovered_from": failed}, goto=END)

    # ------------------------------------------------------------------ 工具节点
    # 顺序即洋葱层次序（第一个在最外层）：拒绝 / 回答在最外层——被拒或已回答的
    # 调用不该走护栏判定与重试；中断在其次，已取消时剩余工具一律不执行；
    # 幂等键必须在任何重试与拦截之前固定；错误转换在安全护栏之外，先判再转；
    # 重试在最内层，只重发工具本身。
    wrappers: list[ToolWrapper] = [reject_rejected_call, answer_answered_call, wrap_cancellation]
    wrappers.append(make_idempotency_wrapper())
    if settings.middleware_enable_tool_error:
        wrappers.append(make_tool_error_wrapper())
    if settings.middleware_enable_workspace_paths:
        wrappers.append(make_workspace_paths_wrapper(settings))
    if settings.middleware_enable_safety:
        wrappers.append(make_safety_wrapper(settings))
    # 传函数而不是快照：MCP 热刷新后新增的写类工具必须立即进入不可重试集合。
    wrappers.append(make_tool_retry_wrapper(non_retryable_tools))
    tool_node = ToolNode(tools, wrap_tool_call=compose_wrappers(wrappers))

    # 缓存白名单只有 model：question / approval 含 interrupt()，实测缓存命中会直接跳过人工
    # 交互且静默返回；tools 执行命令 / 写文件 / 外部调用；prepare 的提示词含会话标识。
    # 不使用 set_node_defaults(cache_policy=...)，避免新增节点被动继承缓存策略。
    model_cache_policy = (
        CachePolicy(
            key_func=build_cache_key_func(
                model_id=model_id or settings.model,
                temperature=settings.model_temperature,
            ),
            ttl=settings.cache_ttl_seconds,
        )
        if cache is not None
        else None
    )

    graph = StateGraph(OrchestrationState, context_schema=RuntimeContext)
    graph.add_node(NODE_PREPARE, prepare)
    # 只有 model 需要节点级重试：prepare 是纯函数（失败应报错而不是重试），
    # question / approval 内含 interrupt()（不进入重试），tools 的整批语义决定了它只能按
    # 单工具重试（见 tool_wrappers.make_tool_retry_wrapper）。
    graph.add_node(
        NODE_MODEL,
        call_model,
        retry_policy=model_retry_policy(),
        cache_policy=model_cache_policy,
        error_handler=recover,
    )
    graph.add_node(NODE_QUESTION, question)
    graph.add_node(NODE_APPROVAL, approval)
    graph.add_node(NODE_TOOLS, tool_node)

    graph.add_edge(START, NODE_PREPARE)
    graph.add_edge(NODE_PREPARE, NODE_MODEL)
    graph.add_conditional_edges(
        NODE_MODEL,
        route_after_model,
        {NODE_QUESTION: NODE_QUESTION, NODE_APPROVAL: NODE_APPROVAL, NODE_TOOLS: NODE_TOOLS, END: END},
    )
    graph.add_conditional_edges(
        NODE_QUESTION,
        route_after_question,
        {NODE_APPROVAL: NODE_APPROVAL, NODE_TOOLS: NODE_TOOLS, END: END},
    )
    graph.add_conditional_edges(
        NODE_APPROVAL,
        route_after_approval,
        {NODE_TOOLS: NODE_TOOLS, END: END},
    )
    graph.add_edge(NODE_TOOLS, NODE_PREPARE)
    return graph.compile(checkpointer=checkpointer, cache=cache)
