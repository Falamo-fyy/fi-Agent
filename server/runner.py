"""Agent 运行的事件流：把一次 invoke / resume 变成可增量传输的事件序列。

这是 Web 服务的**业务核心**，但与 FastAPI 无关——输入是装配好的 Agent 图
与运行时上下文，输出是一个同步事件字典流（starlette 会在线程池里迭代）。
Agent 层保持**纯同步**语义（与 CLI 的 ``invoke`` 完全一致），同步→异步的
桥接属于 Web 适配层的职责，不落在 fiagent/ 里。

前端按事件 ``type`` 分发渲染：

| 事件                 | 载荷                                         | 语义 |
| -------------------- | -------------------------------------------- | ---- |
| ``step``             | ``{id}``                                     | 一次模型调用的开始（思维链一个节点）；工具执行完后再出现即为下一轮 |
| ``reasoning``        | ``{content}``                                | 模型思考链的增量文本（支持扩展思考的模型才有） |
| ``token``            | ``{content}``                                | 助手回答的增量文本 |
| ``tool_call``        | ``{id, name, args}``                         | 模型发起一次工具调用 |
| ``tool_result``      | ``{id, name, content, is_error}``            | 工具执行完毕（内容已截断） |
| ``approval_required``| ``{requests: [{name, args, description}]}``  | 危险操作挂起，等待人工授权 |
| ``question_required``| ``{requests: [{tool_call_id, purpose, questions}]}`` | 缺少参数 / 存在歧义，等待用户作答 |
| ``skill``            | ``{name, description, arguments}``           | 本轮通过 ``/name`` 显式加载了 Skill |
| ``compaction``       | ``{status, ...}``                            | 上下文已压缩 / 压缩失败 |
| ``done``             | ``{content, stats}``                         | 本次运行结束，附完整回答与本轮模型 / 输出速度（``stats`` 见 :func:`_stats_of`） |
| ``aborted``          | ``{message}``                                | 本轮被用户中断（不是错误） |
| ``error``            | ``{message}``                                | 运行失败（流随后关闭） |

斜杠命令另有 ``skill`` / ``skill_list`` 两种事件，由 :mod:`server.routers.chat` 的
``/api/chat`` 在调用 Agent 前生成并并入本事件流（清单命令与未知命令不启动 Agent）。

授权链路与 CLI 同构（复用 :mod:`fiagent.guardrails.approval` 的同一套纯函数）：

1. 图在危险操作上触发 ``interrupt`` → 流结束，产出 ``approval_required``；
2. 决策通过 :func:`resume_input` 变成 ``Command(resume=...)``；
3. 再次进入 :func:`iter_agent_events`，图恢复执行。

提问链路与之并列，但载荷独立（``question_requests`` / ``answers``）：

1. ``ask_user`` 调用在工具执行前挂起 → 产出 ``question_required``；
2. 答案经 :func:`answer_input` 变成 ``Command(resume=...)``；
3. ``question`` 节点把答案写进状态，工具节点短路成 ``ToolMessage``，模型据此继续原任务。

若两类中断同时挂着，``Command(resume=...)`` 的值由重放节点里第一个 ``interrupt()``
消费，因此端点必须先校验挂起顺序；事件层只下发当前应处理的那一种。
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage, convert_to_messages

from fiagent.guardrails.approval import build_decisions, extract_action_requests
from fiagent.compaction.overflow import is_context_overflow
from fiagent.compaction.service import bind_compaction_service
from fiagent.compaction.store import LangGraphHistoryStore
from fiagent.orchestration.messages import REASONING_BLOCK_TYPES, reasoning_of, text_of
from fiagent.guardrails.path_sanitize import SanitizeMode, StreamPathSanitizer, sanitize_args, sanitize_paths
from fiagent.questions import build_answers_resume, extract_question_requests
from fiagent.orchestration.runtime import collect_interrupts

log = logging.getLogger(__name__)

TOOL_RESULT_MAX_CHARS = 2000
#: 这些事件意味着"这一轮回答已经结束"，下发前先把流式缓冲里的尾巴清洗并补发
_FLUSH_BEFORE_EVENTS = frozenset(
    {"done", "error", "aborted", "approval_required", "question_required"}
)
#: 用户中断后在 checkpoint 里落下的标记。没有它，中断发生在模型流式中时
#: 失败的 super-step 不会提交任何消息，历史只剩用户的裸请求——下一轮模型会把
#: "没有回复的请求"当成"还没执行的指令"原样再执行一遍（真实复现过的故障）。
INTERRUPTED_TURN_NOTE = (
    "[已中断] 用户停止了这一轮：上述请求没有执行完成、没有产生结果；"
    "不要重试或继续执行它，等待用户进一步指示。"
)


# --------------------------------------------------------------------------- 文本提取
# ``text_of`` / ``reasoning_of`` / ``REASONING_BLOCK_TYPES`` 已下沉到
# :mod:`fiagent.orchestration.messages`（压缩转写与历史序列化共用同一份口径），本模块仅
# 重新导出，保持既有导入路径 ``server.runner.text_of`` 不变。


def _truncate(text: str, limit: int = TOOL_RESULT_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…（已截断，共 {len(text)} 字符）"


def serialize_request(request: dict[str, Any]) -> dict[str, Any]:
    """把待审批动作收敛成稳定的 JSON 形态（只保留前端需要的字段）。"""
    return {
        "name": request.get("name", "tool"),
        "args": request.get("args", {}) or {},
        "description": request.get("description", ""),
    }


# --------------------------------------------------------------------------- 中断收集
# ``collect_interrupts`` 已下沉到 :mod:`fiagent.orchestration.runtime`（压缩与系统说明的挂起态保护
# 需要同一份判定），本模块重新导出，保持既有导入路径不变。


def append_notes(
    agent: Any,
    config: dict[str, Any],
    texts: Sequence[str],
    *,
    skip_when_interrupted: bool = True,
) -> bool:
    """把一条或多条系统说明追加进 checkpoint，返回是否写入。

    全仓只有这一处往 checkpoint 追加说明性消息（中断标记、后台命令通知），
    因为形态约束是共同的：必须用 ``AIMessage`` 而不是 ``ToolMessage``——后者
    必须配对前序 ``tool_calls``，而被取消的 super-step 里那条调用可能根本没落盘，
    下一轮请求会被模型 API 拒绝。

    ``skip_when_interrupted``：图停在审批 ``interrupt`` 上时跳过写入。实测
    ``update_state`` 在挂起态会清空 interrupt 载荷——随后 ``resume`` 不再执行
    被批准的工具，批准动作被静默丢弃。跳过时返回 ``False``，调用方据此保留
    待写入的说明、留到下一个安全时机。

    写入失败只影响下一轮的上下文质量，不能掩盖中断本身，也不能挡住本轮对话，
    因此记录后吞掉异常并返回 ``False``。
    """
    if not texts:
        return False
    try:
        if skip_when_interrupted and collect_interrupts(agent.get_state(config)):
            return False
        agent.update_state(config, {"messages": [AIMessage(content=text) for text in texts]})
        return True
    except Exception:  # noqa: BLE001 - 没有 checkpointer / 写入失败都不致命
        log.warning("checkpoint 系统说明写入失败", exc_info=True)
        return False


def pending_approval_requests(
    agent: Any,
    config: dict[str, Any],
    *,
    root: Any = None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
) -> list[dict[str, Any]]:
    """查询某会话当前是否挂起审批，返回待审批动作清单（没有则空表）。

    审批参数由模型生成，可能带绝对路径：这里按同一套规则清洗。流式路径上的
    ``approval_required`` 事件已由 :func:`iter_agent_events` 统一处理，但历史恢复
    接口直接返回本函数的产物，不经过事件出口，因此需要在这里洗一次。
    """
    state = agent.get_state(config)
    interrupts = collect_interrupts(state)
    if not interrupts:
        return []
    requests = [serialize_request(r) for r in extract_action_requests(interrupts)]
    return [
        {
            **request,
            "args": sanitize_args(request["args"], root, mode, layer="approval.args"),
            "description": sanitize_paths(
                request["description"], root, mode, layer="approval.description"
            ),
        }
        for request in requests
    ]


def sanitize_question_request(
    request: dict[str, Any],
    root: Any,
    mode: SanitizeMode | str,
    *,
    layer: str = "question",
) -> dict[str, Any]:
    """清洗一条提问请求里所有展示文本，供 SSE 事件与历史恢复共用。

    ``options[].value`` **不清洗**：它是回传给模型的取值，也是答案校验的白名单。
    若把它按路径规则改写，前端展示的值与服务端校验用的值会不一致，用户选择会
    被当成"不在候选项中"而拒绝。
    """
    cleaned = dict(request)
    for key in ("purpose",):
        if isinstance(cleaned.get(key), str):
            cleaned[key] = sanitize_paths(cleaned[key], root, mode, layer=f"{layer}.{key}")
    questions: list[Any] = []
    for question in cleaned.get("questions") or []:
        if not isinstance(question, dict):
            questions.append(question)
            continue
        item = dict(question)
        for key in ("question", "description", "placeholder"):
            if isinstance(item.get(key), str):
                item[key] = sanitize_paths(item[key], root, mode, layer=f"{layer}.{key}")
        options: list[Any] = []
        for option in item.get("options") or []:
            if not isinstance(option, dict):
                options.append(option)
                continue
            entry = dict(option)
            for key in ("label", "description"):
                if isinstance(entry.get(key), str):
                    entry[key] = sanitize_paths(
                        entry[key], root, mode, layer=f"{layer}.option.{key}"
                    )
            options.append(entry)
        item["options"] = options
        questions.append(item)
    cleaned["questions"] = questions
    return cleaned


def pending_question_requests(
    agent: Any,
    config: dict[str, Any],
    *,
    root: Any = None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
) -> list[dict[str, Any]]:
    """查询某会话当前是否挂起提问，返回待回答问题清单（没有则空表）。

    返回值与 ``question_required`` 事件的 ``requests`` 同形，历史恢复接口与
    回答端点都用它，避免"界面看到的问题"和"服务端校验的问题"不是同一份。
    """
    requests = extract_question_requests(collect_interrupts(agent.get_state(config)))
    return [sanitize_question_request(request, root, mode) for request in requests]


def resume_input(requests_count: int, approved: bool) -> Any:
    """把"批 / 不批"变成恢复执行所需的输入（与 CLI 的决策口径一致）。"""
    from langgraph.types import Command

    return Command(resume=build_decisions([approved] * max(requests_count, 1)))


def answer_input(requests: list[dict[str, Any]], payload: dict[str, Any]) -> Any:
    """把界面提交的答案变成恢复执行所需的输入。

    校验发生在 :func:`fiagent.questions.build_answers_resume`：不合法的输入以
    ``QuestionValidationError`` 抛出，由路由层映射成 400，而不是把脏数据写进
    checkpoint。
    """
    from langgraph.types import Command

    return Command(resume=build_answers_resume(requests, payload))


# --------------------------------------------------------------------------- 主事件流
def _pending_messages(messages_input: Any) -> list[Any]:
    """取出本轮待发送的用户消息（仅普通新轮次）。

    恢复输入（``Command(resume=...)``）没有"新消息"，返回空表——此时历史里已有
    用户请求，估算少算一条不影响判定，也避免了凭空构造消息。
    """
    if not isinstance(messages_input, dict):
        return []
    try:
        return list(convert_to_messages(messages_input.get("messages") or []))
    except Exception:  # noqa: BLE001 - 形态异常时按"没有待发送消息"处理
        return []


def _compaction_service(context: Any) -> Any:
    """取本轮使用的压缩服务（按配置构造，不做模块级缓存）。

    ``context.settings`` 可能是测试用的最小替身（只有一两个字段）：缺少压缩配置时
    返回 ``None``，压缩整体不介入，行为与改造前一致。
    """
    settings = getattr(context, "settings", None)
    if settings is None or not hasattr(settings, "compaction_auto"):
        return None
    return bind_compaction_service(settings)


def _compaction_store(agent: Any, config: dict[str, Any]) -> Any:
    """历史读写适配（每次调用构造，持有 agent 与 config 引用）。"""
    return LangGraphHistoryStore(agent, config)


def _compaction_before_turn(
    agent: Any,
    context: Any,
    config: dict[str, Any],
    messages_input: Any,
) -> Iterator[dict[str, Any]]:
    """本轮开始前按阈值判断是否压缩，并把结果作为首个事件下发。

    ``skipped`` 不下发（绝大多数轮次都是"没到阈值"，下发会淹没真正的事件）；
    ``compacted`` 与 ``failed`` 都下发：页面需要显示"上下文已压缩"，失败也要可见。
    """
    service = _compaction_service(context)
    model = getattr(context, "model", None)
    if service is None or model is None:
        return
    outcome = service.maybe_compact(
        _compaction_store(agent, config),
        model=model,
        model_id=str(getattr(context, "model_id", "") or ""),
        summary_model=getattr(context, "compaction_model", None),
        summary_model_id=str(getattr(context, "compaction_model_id", "") or ""),
        pending=_pending_messages(messages_input),
        trigger="auto",
        callbacks=getattr(context, "trace_callbacks", None),
    )
    if outcome.compacted or outcome.status == "failed":
        yield outcome.event()


def _compaction_rescue(agent: Any, context: Any, config: dict[str, Any]) -> Any:
    """provider 报"输入过长"后的一次补偿压缩；不可用时返回 ``None``。"""
    service = _compaction_service(context)
    model = getattr(context, "model", None)
    if service is None or model is None:
        return None
    return service.compact(
        _compaction_store(agent, config),
        model=model,
        model_id=str(getattr(context, "model_id", "") or ""),
        summary_model=getattr(context, "compaction_model", None),
        summary_model_id=str(getattr(context, "compaction_model_id", "") or ""),
        trigger="overflow",
        callbacks=getattr(context, "trace_callbacks", None),
    )


@dataclass
class _SegmentState:
    """一段 ``fiagent.stream`` 的流式状态。

    ``step_index`` 跨段延续（前端按它切节点），其余字段在"下一段流"时复位：
    恢复后是新的模型调用，缓冲与"上一段仍开着"的标志都不再属于新段。
    """

    #: 已发出的 step 序号；跨段累加，保证 id 唯一
    step_index: int = 0
    #: 当前模型调用是否已经发过 step
    step_open: bool = False
    #: 工具调用增量缓冲：id → {name, args_str, emitted}
    pending_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: tool_call_chunk 的 index → 槽位 key（后续增量只带 index 不带 id）
    index_map: dict[int, str] = field(default_factory=dict)

    def start_new_call(self) -> None:
        """进入下一段流之前复位：清空调用缓冲，并要求下一段重发 step。"""
        self.step_open = False
        self.pending_calls = {}
        self.index_map = {}


@dataclass
class _OutputStats:
    """本轮输出性能的计时与计数（随 ``done`` 下发，并按消息落会话库）。

    生成速度只累计**连续增量段**：工具执行期间模型没有在产出 token，那段时间
    计入速度会把"工具跑了 30 秒"算成"模型很慢"。每段从第一个增量算到最后一个
    增量，段之间由 ``ToolMessage``（模型调用结束）切开。
    """

    #: 本轮起点（首个事件之前），用于算首字延迟
    started_at: float = field(default_factory=time.monotonic)
    #: 首个正文 / 思考增量的时间；整轮没有输出时保持 ``None``
    first_output_at: float | None = None
    #: 当前连续增量段里最后一个增量的时间
    last_output_at: float = 0.0
    #: 当前连续增量段的起点；``None`` 表示当前没有正在累积的段
    segment_started_at: float | None = None
    #: 已收尾各段的生成时长之和（秒）
    generation_seconds: float = 0.0
    #: 本轮产出的字符数（正文 + 思考），厂商不回 usage 时按它折算 token
    chars: int = 0
    #: step → 该次模型调用上报的 output_tokens（流式块里是累计值，取最大值）
    usage_tokens: dict[int, int] = field(default_factory=dict)

    def mark_output(self, text: str) -> None:
        """记入一段增量文本。"""
        if not text:
            return
        now = time.monotonic()
        if self.first_output_at is None:
            self.first_output_at = now
        if self.segment_started_at is None:
            self.segment_started_at = now
        self.last_output_at = now
        self.chars += len(text)

    def absorb_usage(self, message: Any, step_index: int) -> None:
        """收集厂商回填的 ``output_tokens``（多数供应商只在最后一块给）。"""
        usage = getattr(message, "usage_metadata", None)
        if not isinstance(usage, dict):
            return
        tokens = usage.get("output_tokens")
        if isinstance(tokens, int) and tokens > 0:
            self.usage_tokens[step_index] = max(self.usage_tokens.get(step_index, 0), tokens)

    def close_segment(self) -> None:
        """结束当前增量段，把这一段的真实生成时长累加进总时长。"""
        if self.segment_started_at is None:
            return
        self.generation_seconds += max(self.last_output_at - self.segment_started_at, 0.0)
        self.segment_started_at = None

    def tokens(self, chars_per_token: float) -> tuple[int, bool]:
        """``(输出 token 数, 是否估算)``：有 usage 用实测值，否则按字符数折算。

        折算向上取整：几个字的短回答也要显示成 1 token，而不是 0（0 会被前端
        当成"本轮没有输出"，整行信息都不显示）。
        """
        if self.usage_tokens:
            return sum(self.usage_tokens.values()), False
        if self.chars <= 0:
            return 0, True
        return math.ceil(self.chars / max(chars_per_token, 0.1)), True


def _stream_segment(
    agent: Any,
    context: Any,
    config: dict[str, Any],
    messages_input: Any,
    segment: _SegmentState,
    stats: _OutputStats,
) -> Iterator[dict[str, Any]]:
    """跑一段 ``fiagent.stream`` 并把 chunk 翻译成事件，结束时补齐未发出的工具调用。

    只负责"模型输出 → 事件"，不判断中断类型；中断检查由 :func:`_stream_once`
    在每段结束后统一做。
    """
    # durability 由配置决定（默认 sync）：幂等键由 tool_call_id 派生、与落盘时序
    # 无关，但恢复点回退会让已执行的外部副作用被重放，async/exit 会放大这个窗口。
    stream = agent.stream(
        messages_input,
        config=config,
        context=context,
        stream_mode="messages",
        durability=_durability_of(context),
    )
    try:
        for chunk in stream:
            message = chunk[0] if isinstance(chunk, tuple) and len(chunk) == 2 else chunk
            if isinstance(message, AIMessageChunk):
                if not segment.step_open:
                    # 一段连续增量 = 一次模型调用：开头发 step，前端据此切节点
                    segment.step_index += 1
                    segment.step_open = True
                    yield {"type": "step", "id": f"step-{segment.step_index}"}
                # usage 可能只出现在不带正文的收尾块里，必须在判空之前收
                stats.absorb_usage(message, segment.step_index)
                reasoning = reasoning_of(message)
                if reasoning:
                    stats.mark_output(reasoning)
                    yield {"type": "reasoning", "content": reasoning}
                yield from _drain_tool_calls(
                    message, segment.pending_calls, segment.index_map
                )
                text = text_of(message)
                if text:
                    stats.mark_output(text)
                    yield {"type": "token", "content": text}
            elif isinstance(message, ToolMessage):
                # 工具执行完毕：关闭当前模型调用，下一次增量必属新一轮
                segment.step_open = False
                # 工具执行期间模型不在生成，这段空档不计入输出速度
                stats.close_segment()
                # 工具即将执行：把尚未发出的 tool_call 兜底补齐（零参数工具 / 参数形态异常）
                yield from _flush_pending_tool_calls(segment.pending_calls)
                yield {
                    "type": "tool_result",
                    "id": getattr(message, "tool_call_id", "") or "",
                    "name": getattr(message, "name", "") or "tool",
                    "content": _truncate(text_of(message)),
                    "is_error": getattr(message, "status", "success") == "error",
                }
    finally:
        # 本段的最后一批增量到此为止：先收掉仍在累积的生成时长，再关图的事件流。
        stats.close_segment()
        # 取消/异常时主动关闭图的事件流：否则生成器要等 GC 才收尾，
        # 期间 checkpoint 可能停在"模型已调、工具未落"的中间态。
        # 关闭本身失败不能掩盖主流程的结果（异常已在上面分派为事件）。
        try:
            stream.close()
        except Exception:  # noqa: BLE001 - 收尾失败只影响资源释放时机
            pass

    yield from _flush_pending_tool_calls(segment.pending_calls)


def _stream_once(
    agent: Any,
    context: Any,
    config: dict[str, Any],
    messages_input: Any,
) -> Iterator[dict[str, Any]]:
    """驱动图跑完一轮，产出事件流（异常向上抛，由调用方分类）。

    结构是"跑一段 → 看停在什么中断上 → 决定是否继续"：普通轮次只有一段；
    审批 / 提问挂起时下发对应事件并结束本轮流，由独立端点恢复执行。
    """
    segment = _SegmentState()
    stats = _OutputStats()
    cancellation = _cancellation_of(context)
    # 本轮流式开始前的消息条数：``done`` 只允许回看这之后的消息。模型被输出上限
    # 截断时本轮可能只有思考块、没有正文，若不按轮截断就会取到上一轮的回答。
    turn_start = _message_count(agent, config)
    while True:
        yield from _stream_segment(agent, context, config, messages_input, segment, stats)

        if cancellation is not None and cancellation.cancelled:
            # 工具节点已把结果写进 checkpoint，这里只结束本轮，不再发起下一次模型调用。
            _mark_interrupted_turn(agent, config)
            yield _aborted_event()
            return

        # 流正常结束：先看是否挂在提问 / 审批中断上，否则给出最终回答
        state = agent.get_state(config)
        interrupts = collect_interrupts(state)
        questions = extract_question_requests(interrupts)
        if questions:
            yield {"type": "question_required", "requests": questions}
            return
        if not interrupts:
            yield {
                "type": "done",
                "content": _final_text(state, turn_start),
                **_recovery_of(state),
                **_truncation_of(state, turn_start),
                **_stats_of(stats, state, turn_start, context),
            }
            return

        requests = [serialize_request(r) for r in extract_action_requests(interrupts)]
        yield {"type": "approval_required", "requests": requests}
        return


def _iter_agent_events_raw(
    agent: Any,
    context: Any,
    config: dict[str, Any],
    messages_input: Any,
) -> Iterator[dict[str, Any]]:
    """驱动一次 Agent 运行，产出**未清洗**的事件字典流。

    这是原始事件源：文本里可能带着工作区物理路径（模型复述、工具输出、异常消息）。
    对外请用 :func:`iter_agent_events`，它在出口统一做路径归一化。

    ``messages_input`` 是新提问（``{"messages": [...]}``）或恢复输入
    （:func:`resume_input` 的结果）——两者与 CLI 的 ``invoke`` 输入完全一致。

    先做压缩判定（首个事件可能是 ``compaction``），再判定一次显式 Skill 卡片并跑图；
    图因"输入过长"失败时补偿压缩一次并重跑（**每轮最多一次**，且只对普通新轮次）。
    """
    cancellation = _cancellation_of(context)
    if cancellation is not None and cancellation.cancelled:
        # 还没开始就已取消：不启动模型调用，直接告知前端本轮结束。
        yield _aborted_event()
        return

    yield from _compaction_before_turn(agent, context, config, messages_input)

    # 只有普通新轮次做 overflow 补救：``Command(resume=...)`` 重放恢复节点的时序
    # 依赖 checkpoint 里的中断状态，重跑可能重复消费决策，收益不抵风险。
    rescue_available = isinstance(messages_input, dict)
    while True:
        try:
            yield from _stream_once(agent, context, config, messages_input)
            return
        except Exception as exc:  # noqa: BLE001 - 错误要作为事件呈现给前端，而不是断流
            if cancellation is not None and cancellation.cancelled:
                # 模型节点在流式中途取消：失败的 super-step 不会提交任何消息，
                # 必须在这里补上中断标记，否则历史只剩用户的裸请求。
                _mark_interrupted_turn(agent, config)
                yield _aborted_event()
                return
            if rescue_available and is_context_overflow(exc):
                rescue_available = False
                outcome = _compaction_rescue(agent, context, config)
                if outcome is not None and outcome.compacted:
                    yield outcome.event()
                    continue
                if outcome is not None and outcome.status == "failed":
                    yield outcome.event()
            yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            return


def _mark_interrupted_turn(agent: Any, config: dict[str, Any]) -> None:
    """把"这一轮被用户中断"追加进 checkpoint（写一条 :class:`AIMessage`）。

    两种中断时机都靠它收尾：中断发生在工具执行中时，``[shell] 已被用户中断`` 的
    ToolMessage 只说明了单个工具的下场，"整轮已停止、不要重试"仍要靠标记补充；
    中断发生在模型流式中时，checkpoint 里只有用户的裸请求，没有标记下一轮就会
    重跑被停掉的命令。

    两类情况由 :func:`append_notes` 判定后跳过：本轮还没开始就被取消（用户消息
    都没进 checkpoint，无上下文可标），以及审批挂起（图停在 interrupt 上，追加
    消息会与挂起状态混在一起）。
    """
    append_notes(agent, config, [INTERRUPTED_TURN_NOTE])


def _cancellation_of(context: Any) -> Any:
    """取本轮的取消信号；没有（CLI / 测试）返回 ``None``。"""
    return getattr(context, "cancellation", None)


def _aborted_event() -> dict[str, str]:
    """用户主动中断的收尾事件；与 ``error`` 区分，前端不应当成故障提示。"""
    return {"type": "aborted", "message": "本轮已被用户中断"}


def iter_agent_events(
    agent: Any,
    context: Any,
    config: dict[str, Any],
    messages_input: Any,
) -> Iterator[dict[str, Any]]:
    """对外事件流：原始事件逐个做路径归一化后下发（响应出口兜底）。

    为什么包在出口而不是在各处 ``yield`` 上逐个改：下行事件形态有多种（token /
    reasoning / tool_call / tool_result / approval_required / question_required /
    done / error），任何一处漏改就是一条泄漏通道；包一层可以把"所有下行文本"
    收敛到一个函数里。提问事件里的 ``questions`` 文本另有专门的清洗分支。

    流式增量（``token`` / ``reasoning``）用 :class:`StreamPathSanitizer` 单独处理：
    一条路径会被切成多个 delta，逐段清洗会漏，因此按事件累积、只扣住未写完的那一段。
    """
    root, mode = _sanitize_target(context)
    token_sanitizer = StreamPathSanitizer(root, mode, layer="stream.token")
    reasoning_sanitizer = StreamPathSanitizer(root, mode, layer="stream.reasoning")
    streams = ((token_sanitizer, "token"), (reasoning_sanitizer, "reasoning"))

    for event in _iter_agent_events_raw(agent, context, config, messages_input):
        event_type = event.get("type")
        if event_type == "token":
            piece = token_sanitizer.feed(str(event.get("content") or ""))
            if piece:
                yield {**event, "content": piece}
            continue
        if event_type == "reasoning":
            piece = reasoning_sanitizer.feed(str(event.get("content") or ""))
            if piece:
                yield {**event, "content": piece}
            continue
        if event_type in _FLUSH_BEFORE_EVENTS:
            # 收尾事件之前必须先补发被扣住的尾巴，否则顺序错乱（正文被排到结束之后）
            for sanitizer, kind in streams:
                tail = sanitizer.flush()
                if tail:
                    yield {"type": kind, "content": tail}
        yield _sanitize_event(event, root, mode)


def sanitize_events(
    events: Iterator[dict[str, Any]],
    context: Any,
) -> Iterator[dict[str, Any]]:
    """对**不经 Agent** 的事件流做与 :func:`iter_agent_events` 相同的路径归一化。

    ``iter_agent_events`` 只包裹"驱动图运行"的事件流；``/compact`` 这类旁路事件源
    的失败信息同样可能携带服务器物理路径（异常文本、OSError 消息），必须过同一套
    清洗才能下发，否则就存在第二条"未清洗的下行通道"。
    """
    root, mode = _sanitize_target(context)
    for event in events:
        yield _sanitize_event(event, root, mode)


def _sanitize_target(context: Any) -> tuple[Any, SanitizeMode]:
    """取本次运行的（工作区根, 清洗模式）。"""
    settings = getattr(context, "settings", None)
    mode = SanitizeMode.parse(getattr(settings, "path_sanitize_mode", None))
    return getattr(context, "root", None), mode


def _durability_of(context: Any) -> str:
    """取本次运行的检查点落盘时机（缺配置时用 sync，宁可慢也不丢写入）。"""
    settings = getattr(context, "settings", None)
    value = getattr(settings, "agent_checkpoint_durability", None)
    return value if value in {"sync", "async", "exit"} else "sync"


#: 需要按同一套规则清洗物理路径的**自由文本**字段：(字段名, 审计层名模板)。
#:
#: 这是"所有下行自由文本都经过清洗"的唯一登记点：新增自由文本字段时加一行即可，
#: 不必再改 :func:`_sanitize_event` 的函数体。历史上只登记过 content / message /
#: args / requests，结果 ``approval_auto.reason`` 与 ``approval_required.auto_blocked``
#: 这两个后加的字段漏掉了清洗——改用表驱动就是为了让遗漏在代码结构上更显眼。
#:
#: 结构化字段（``args`` / ``requests``）不走这张表，它们要递归清洗每个值。
_TEXT_EVENT_FIELDS: tuple[tuple[str, str], ...] = (
    ("content", "stream.{event_type}"),
    ("message", "stream.{event_type}.message"),
    ("summary", "stream.{event_type}.summary"),
    ("description", "stream.{event_type}.description"),
    ("reason", "stream.{event_type}.reason"),
    ("auto_blocked", "stream.{event_type}.auto_blocked"),
)


def _sanitize_event(
    event: dict[str, Any], root: Any, mode: SanitizeMode
) -> dict[str, Any]:
    """清洗一个事件里的所有文本字段。

    自由文本按 :data:`_TEXT_EVENT_FIELDS` 逐字段清洗；``args`` 与 ``requests``
    是结构化字段，单独递归处理（``question_required`` 的提问文本另有专门规则）。
    """
    event_type = str(event.get("type") or "event")
    cleaned = dict(event)

    for field_name, layer in _TEXT_EVENT_FIELDS:
        value = cleaned.get(field_name)
        if isinstance(value, str):
            cleaned[field_name] = sanitize_paths(
                value, root, mode, layer=layer.format(event_type=event_type)
            )
    if "args" in cleaned:
        cleaned["args"] = sanitize_args(
            cleaned["args"], root, mode, layer=f"stream.{event_type}.args"
        )
    requests = cleaned.get("requests")
    if isinstance(requests, list):
        if event_type == "question_required":
            cleaned["requests"] = [
                sanitize_question_request(
                    request, root, mode, layer=f"stream.{event_type}.requests"
                )
                if isinstance(request, dict)
                else request
                for request in requests
            ]
        else:
            cleaned["requests"] = [
                {
                    **request,
                    "args": sanitize_args(
                        request.get("args", {}), root, mode, layer=f"stream.{event_type}.args"
                    ),
                    "description": sanitize_paths(
                        str(request.get("description") or ""),
                        root,
                        mode,
                        layer=f"stream.{event_type}.description",
                    ),
                }
                if isinstance(request, dict)
                else request
                for request in requests
            ]
    return cleaned


def _drain_tool_calls(
    chunk: AIMessageChunk,
    pending: dict[str, dict[str, Any]],
    index_map: dict[int, str],
) -> list[dict[str, Any]]:
    """累积工具调用增量；参数 JSON 一旦可解析就发出 ``tool_call`` 事件（每个 id 只发一次）。

    两条通道并存：

    * **增量通道**（权威）：真实 SDK 按块吐 ``tool_call_chunks``，首块带
      ``id``，后续块只有 ``index``——用 ``index_map`` 把它们归到同一槽位；
    * **完整通道**（兜底）：整块携带完整 ``tool_calls`` 的非流式实现。
      仅当本块没有任何增量片段时才使用，避免被半解析形态抢先污染参数。
    """
    events: list[dict[str, Any]] = []
    has_chunks = bool(chunk.tool_call_chunks)

    for piece in chunk.tool_call_chunks or []:
        call_id = piece.get("id")
        index = piece.get("index")
        if call_id is not None:
            key = str(call_id)
        elif index is not None and index in index_map:
            key = index_map[index]
        elif index is not None:
            key = f"idx_{index}"
        else:
            key = f"anon_{len(pending)}"
        if call_id is not None and index is not None:
            index_map[index] = key
        slot = pending.setdefault(key, {"name": "", "args_str": "", "emitted": False})
        name = piece.get("name") or ""
        if name and not slot["name"]:
            slot["name"] = name
        slot["args_str"] += piece.get("args") or ""

    if not has_chunks:
        for call in chunk.tool_calls or []:
            call_id = call.get("id")
            key = str(call_id) if call_id is not None else f"tc_{len(pending)}"
            slot = pending.setdefault(key, {"name": "", "args_str": "", "emitted": False})
            if not slot["name"] and call.get("name"):
                slot["name"] = call["name"]
            if not slot["args_str"] and call.get("args") is not None:
                slot["args_str"] = json.dumps(call["args"], ensure_ascii=False)

    for key, slot in pending.items():
        if slot["emitted"] or not slot["name"]:
            continue
        args = _try_parse_args(slot["args_str"])
        if args is None:
            # 参数还没流完整，等下一片
            continue
        slot["emitted"] = True
        events.append({"type": "tool_call", "id": key, "name": slot["name"], "args": args})
    return events


def _flush_pending_tool_calls(pending: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """把尚未发出的工具调用按"最佳已知参数"补齐（工具执行前调用）。

    零参数工具的参数增量可能是空串，永远解析不出 JSON；此时用 ``{}`` 兜底，
    保证前端总能看到"调用了哪个工具"，顺序仍在 ``tool_result`` 之前。
    """
    events: list[dict[str, Any]] = []
    for key, slot in pending.items():
        if slot["emitted"] or not slot["name"]:
            continue
        args = _try_parse_args(slot["args_str"]) or {}
        slot["emitted"] = True
        events.append({"type": "tool_call", "id": key, "name": slot["name"], "args": args})
    return events


def _try_parse_args(raw: str) -> dict[str, Any] | None:
    """参数增量 JSON 解析；没拼完整（含空串）返回 ``None``，绝不提前发半成品。"""
    if not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else {"value": value}


def _message_count(agent: Any, config: dict[str, Any]) -> int:
    """当前 checkpoint 里的消息条数（本轮流式开始前的基线）。"""
    state = agent.get_state(config)
    values = getattr(state, "values", None) or {}
    return len(values.get("messages") or [])


def _turn_messages(state: Any, since: int) -> list[Any]:
    """只取本轮新增的消息（``since`` 是流式开始前的条数）。"""
    values = getattr(state, "values", None) or {}
    messages = values.get("messages") or []
    if not since:
        return list(messages)
    return list(messages[since:])


def _final_ai_message(state: Any, since: int = 0) -> Any | None:
    """取**本轮**最后一条有正文的 AI 消息（没有则 ``None``）。"""
    for message in reversed(_turn_messages(state, since)):
        if isinstance(message, AIMessage) and text_of(message).strip():
            return message
    return None


def _final_text(state: Any, since: int = 0) -> str:
    """取**本轮**最后一条有正文的 AI 消息作为完整回答。

    必须按轮截断，不能从全量历史倒序查找：模型可能因输出上限（``stop_reason``
    为 ``max_tokens``）在思考阶段被截断，整轮只留下 thinking 块、没有正文；此时全量
    倒序会跨过用户消息取到**上一轮**的回答，前端在 ``done`` 无正文时会新建气泡
    填入这段旧文本，表现成"把上一轮回复又发了一遍"。
    """
    message = _final_ai_message(state, since)
    return text_of(message) if message is not None else ""


def _model_label(message: Any, context: Any) -> str:
    """本轮使用的模型展示名。

    优先用厂商回填在消息元数据里的模型名（例如 ``deepseek-chat``）：自定义模型的
    内部标识（``custom:xxx``）对用户没有意义。拿不到时回退到本次运行的模型标识，
    审批 / 提问恢复链路没有解析过模型，由 Web 层按会话记住的模型补齐。
    """
    metadata = getattr(message, "response_metadata", None) if message is not None else None
    if isinstance(metadata, dict):
        for key in ("model_name", "model_id", "model"):
            value = str(metadata.get(key) or "").strip()
            if value:
                return value
    return str(getattr(context, "model_id", "") or "")


def _stats_of(
    stats: _OutputStats, state: Any, since: int, context: Any
) -> dict[str, Any]:
    """本轮输出性能：随 ``done`` 下发，并由 Web 层按消息落会话库。

    ``output_tokens`` 在有 ``usage_metadata`` 时是实测值（``estimated=false``），
    否则按字符数折算（``estimated=true``）。速度只算生成时段，不含工具执行与
    排队等待，因此与"用户感知的秒级吞吐"可能有差异。
    """
    message = _final_ai_message(state, since)
    settings = getattr(context, "settings", None)
    chars_per_token = getattr(settings, "agent_token_chars_per_token", 4.0) or 4.0
    tokens, estimated = stats.tokens(float(chars_per_token))
    if tokens <= 0 and message is not None:
        # 非流式模型不产生增量块：本轮没有可计时的输出，退化成按最终回答长度估算，
        # 至少让 token 数可用（首字延迟与速度拿不到，前端因此不显示）。
        tokens = math.ceil(len(text_of(message)) / max(float(chars_per_token), 0.1))
        estimated = True
    generation_ms = int(round(stats.generation_seconds * 1000))
    first_token_ms = (
        0
        if stats.first_output_at is None
        else int(round((stats.first_output_at - stats.started_at) * 1000))
    )
    per_second = round(tokens / (generation_ms / 1000), 1) if generation_ms > 0 else 0.0
    return {
        "stats": {
            "message_id": str(getattr(message, "id", "") or ""),
            "model": _model_label(message, context),
            "output_tokens": tokens,
            "estimated": estimated,
            "first_token_ms": first_token_ms,
            "generation_ms": generation_ms,
            "tokens_per_second": per_second,
        }
    }


def _truncation_of(state: Any, since: int) -> dict[str, Any]:
    """本轮是否因输出长度上限被截断（最后一条 AI 消息只有思考、没有正文）。

    命中时在 ``done`` 里附加 ``truncated: true``，让前端说明"没有正文"而不是
    静默结束——否则用户只看到思考链走完就没有下文。
    """
    turn = _turn_messages(state, since)
    for message in reversed(turn):
        if not isinstance(message, AIMessage):
            continue
        if text_of(message).strip():
            return {}
        metadata = getattr(message, "response_metadata", None) or {}
        stop_reason = str(metadata.get("stop_reason") or metadata.get("finish_reason") or "")
        if stop_reason in {"max_tokens", "length"}:
            return {"truncated": True}
        return {}
    return {}


def _recovery_of(state: Any) -> dict[str, Any]:
    """取出"本轮由 error_handler 补偿过"的节点名（没有则不附加字段）。

    补偿是正常结束（``error_handler`` 返回 ``Command(goto=END)``），因此它会出现在
    ``done`` 事件里而不是 ``error`` 事件里；前端据此提示"本轮是失败收尾"，
    而不是把 ``[recover]`` 文案当成正常回答的一部分。
    """
    values = getattr(state, "values", None) or {}
    failed = values.get("recovered_from")
    return {"recovered_from": failed} if failed else {}
