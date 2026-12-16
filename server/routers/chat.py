"""对话路由：SSE 提问、审批 / 提问恢复、停止与后台命令管理。"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from itertools import chain
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from fiagent.guardrails.path_sanitize import sanitize_paths
from fiagent.processes import registry as background_registry
from fiagent.questions import (
    MAX_QUESTIONS,
    MAX_SELECTED,
    QuestionValidationError,
    first_interrupt_is_question,
)
from fiagent.skills.registry import describe_skills, resolve_command
from server import isolation, sessions, turn_stats
from server.compact_events import compact_events as _compact_events
from server.deps import NOT_FOUND_MESSAGE, ServerContext
from server.limits import TurnBudget, WorkspaceQuotaExceeded, enforce_turn_budget
from server.models import (
    ModelNotConfiguredError,
    ThreadOwnershipError,
    UnknownModelError,
)
from server.notices import format_process_stopped
from server.runner import (
    answer_input,
    collect_interrupts,
    iter_agent_events,
    pending_approval_requests,
    pending_question_requests,
    resume_input,
    sanitize_events,
)
from server.runs import ConcurrentTurn
from server.sse import sse_response

#: 停止接口等待本轮真正退出的上限（秒）。等待是为了让前端停止后立刻能发新消息，
#: 否则会撞上"上一轮仍在停止中"的 409。超时也照常返回，由前端提示用户重试。
STOP_WAIT_SECONDS = 10.0

log = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """提问请求体。"""

    thread_id: str = Field(min_length=1, description="会话 ID（thread_id，服务端生成）")
    prompt: str = Field(min_length=1, description="用户提问")
    model: str | None = Field(default=None, description="本次使用的模型 id；留空用默认模型")
    #: 单用户本地部署默认采集轨迹；受全局 ``TRACE_ENABLED`` 总开关约束。
    trace: bool = Field(default=True, description="是否为这一轮采集全链路轨迹")


class ApprovalDecision(BaseModel):
    """审批决策请求体；决策作用于当前挂起的**全部**待审批动作。"""

    approved: bool
    trace: bool = Field(default=True, description="恢复执行是否继续采集轨迹")


class QuestionAnswer(BaseModel):
    """提问答案请求体；结构与取值由 :mod:`fiagent.questions` 在服务端校验。"""

    answers: list[dict[str, Any]] = Field(
        default_factory=list,
        # 上限与 :func:`fiagent.questions.build_answers_resume` 同源，避免两处常量漂移。
        max_length=MAX_QUESTIONS * MAX_SELECTED,
        description="每项含 question_id / selected / custom / skipped",
    )
    skipped: bool = Field(default=False, description="整卡跳过时不再检查必填项")
    trace: bool = Field(default=True, description="恢复执行是否继续采集轨迹")


def build_router(ctx: ServerContext) -> APIRouter:
    settings = ctx.settings
    models = ctx.models
    router = APIRouter()

    # ------------------------------------------------------------------ 对话（SSE）
    @router.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        principal = ctx.principal(request)
        ctx.require_thread(principal, body.thread_id)

        space = ctx.space(principal)
        usage = isolation.workspace_usage_bytes(
            space.workspace_root,
            limit=settings.agent_workspace_quota_bytes,
            skip_dirs=settings.web_workspace_ignore_dirs,
        )
        if usage > settings.agent_workspace_quota_bytes:
            raise HTTPException(
                status_code=WorkspaceQuotaExceeded.http_status,
                detail=(
                    f"工作区占用已超过上限（{usage} 字节 > "
                    f"{settings.agent_workspace_quota_bytes} 字节），请清理后再试"
                ),
            )

        # 并发额度在**发送响应头之前**占用：超限必须是 429，而不是流里的 error。
        ctx.guard.try_acquire(principal)
        run = None
        trace_run = None
        try:
            # 斜杠命令在协议层展开：清单命令与未知命令都不进入 Agent（不消耗模型调用），
            # 命中 Skill 时把注入指令的文本作为本轮用户消息，并在事件流开头加一条提示。
            resolution = resolve_command(body.prompt, enabled=settings.skill_enabled)
            if resolution.kind in {"help", "unknown"}:
                events: Iterator[dict[str, Any]]
                if resolution.kind == "help":
                    events = iter([{"type": "skill_list", "skills": describe_skills()}])
                else:
                    events = iter([{"type": "error", "message": resolution.message}])
                return sse_response(
                    events,
                    on_finish=lambda: ctx.guard.release(principal),
                    on_disconnect=lambda: None,
                )

            # 同一会话串行：上一轮还没退完就发新消息，两个 super-step 会交错写
            # 同一份 checkpoint（历史悬空 tool_call 就是这样产生的）。
            try:
                run = ctx.runs.begin(body.thread_id)
            except ConcurrentTurn as exc:
                raise HTTPException(
                    status_code=409,
                    detail="上一轮仍在停止中，请稍后再试",
                ) from exc

            try:
                model_id = models.remember(body.thread_id, body.model, principal=principal)
                agent = models.agent_for(model_id, principal=principal)
            except UnknownModelError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except ThreadOwnershipError:
                raise HTTPException(status_code=404, detail=NOT_FOUND_MESSAGE) from None
            except ModelNotConfiguredError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - 装配失败（缺 SDK / 凭据）回给前端展示
                raise HTTPException(
                    status_code=500,
                    detail=f"模型 {body.model} 装配失败：{type(exc).__name__}: {exc}",
                ) from exc

            runtime_model, runtime_model_id = models.runtime_model(
                model_id, principal=principal
            )
            # 压缩专用模型在这里解析一次（与 runtime_model 同源、进同一份缓存），
            # 自动压缩 / overflow 补救 / /compact 都从上下文取，不再各自构造客户端。
            compaction_pair = models.compaction_model_for(
                principal=principal,
                session_model=runtime_model,
                session_model_id=runtime_model_id,
            )
            compaction_model, compaction_model_id = (
                compaction_pair if compaction_pair is not None else (None, "")
            )
            if body.trace:
                trace_run = ctx.traces.begin_new(
                    principal,
                    body.thread_id,
                    prompt=body.prompt,
                    model=runtime_model_id,
                )
            context, config = ctx.context(
                body.thread_id,
                principal,
                run.cancellation,
                model=runtime_model,
                model_id=runtime_model_id,
                compaction_model=compaction_model,
                compaction_model_id=compaction_model_id,
                trace_run=trace_run,
            )

            def _finish() -> None:
                """流结束（正常 / 断开）时归还额度并注销本轮。"""
                ctx.guard.release(principal)
                ctx.runs.finish(run)

            if resolution.kind == "compact":
                # /compact：只做压缩，不启动 Agent、不消耗模型对话额度以外的工具。
                # 仍然占用会话互斥（runs），避免与正在跑的一轮并发写 checkpoint。
                # 事件必须过 sanitize_events：失败信息里的异常文本可能带服务器物理
                # 路径，自动压缩经 iter_agent_events 有这层保护，旁路事件源要一致。
                compact_stream = sanitize_events(
                    _compact_events(
                        settings, agent=agent, context=context, config=config
                    ),
                    context,
                )
                if trace_run is not None:
                    compact_stream = ctx.traces.wrap(trace_run, compact_stream)
                return sse_response(
                    compact_stream,
                    on_finish=_finish,
                    on_disconnect=run.cancellation.cancel,
                )

            # 会话互斥已到手、Agent 还没启动：此刻注入"后台命令已结束"的通知是
            # 唯一安全的时机（不会与运行中的 super-step 并发写 checkpoint）。
            ctx.flush_background_notices(agent, config, body.thread_id)
            sessions.touch_session(
                ctx.sessions_path(principal), body.thread_id, first_prompt=body.prompt
            )
            # 斜杠命令的提示卡片由协议层在事件流开头补发；不进入会话历史。
            prompt = resolution.prompt
            inputs = {"messages": [{"role": "user", "content": prompt}]}
            stream: Iterator[dict[str, Any]] = iter_agent_events(agent, context, config, inputs)
            if resolution.kind == "skill" and resolution.skill is not None:
                notice: dict[str, Any] = {
                    "type": "skill",
                    "name": resolution.skill.name,
                    "description": resolution.skill.description,
                    "arguments": resolution.arguments,
                }
                stream = chain([notice], stream)
            budget = TurnBudget(
                timeout_seconds=settings.agent_turn_timeout_seconds,
                max_tokens=settings.agent_turn_max_tokens,
                chars_per_token=settings.agent_token_chars_per_token,
            )
            # 超时/超 token 与用户停止走同一条取消路径：停模型、杀工具子进程。
            events = enforce_turn_budget(
                stream, budget, on_limit=run.cancellation.cancel
            )
            # 本轮模型 / 输出速度：done 里补模型标识并按消息落会话库，历史恢复可回放
            events = turn_stats.annotate(
                events, path=ctx.sessions_path(principal), thread_id=body.thread_id
            )
            if trace_run is not None:
                events = ctx.traces.wrap(trace_run, events)

            return sse_response(
                events,
                on_finish=_finish,
                on_disconnect=run.cancellation.cancel,
            )
        except BaseException as exc:
            # 请求体在发流之前就失败了：立刻归还额度，避免配额泄漏。
            if trace_run is not None:
                trace_run.finish("error", error_code=type(exc).__name__, error_message=str(exc))
            if run is not None:
                ctx.runs.finish(run)
            ctx.guard.release(principal)
            raise

    @router.post("/api/sessions/{thread_id}/approval")
    async def approval(
        thread_id: str, body: ApprovalDecision, request: Request
    ) -> StreamingResponse:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        context, config = ctx.context(thread_id, principal)
        # 恢复执行沿用该会话挂起时所用的模型（前端中途切换下拉框不影响本次恢复）
        try:
            agent = models.agent_for_thread(thread_id, principal=principal)
        except ModelNotConfiguredError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # 恢复值会被重放节点里第一个 interrupt() 消费：提问挂起时先答问题，
        # 否则 decisions 会被提问中断当成答案结构，会话状态随之损坏。
        if first_interrupt_is_question(collect_interrupts(agent.get_state(config))):
            raise HTTPException(status_code=409, detail="当前挂起的是提问，请先回答提问")
        requests = pending_approval_requests(agent, config)
        if not requests:
            raise HTTPException(status_code=409, detail="该会话没有挂起的审批请求")
        inputs = resume_input(len(requests), body.approved)
        return ctx.resume_stream(
            thread_id,
            principal,
            agent,
            inputs,
            trace=body.trace,
            resume_label="审批通过" if body.approved else "审批拒绝",
        )

    @router.post("/api/sessions/{thread_id}/answer")
    async def answer(
        thread_id: str, body: QuestionAnswer, request: Request
    ) -> StreamingResponse:
        """提交挂起提问的答案，并以同一条 SSE 契约恢复执行。"""
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        context, config = ctx.context(thread_id, principal)
        try:
            agent = models.agent_for_thread(thread_id, principal=principal)
        except ModelNotConfiguredError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not first_interrupt_is_question(collect_interrupts(agent.get_state(config))):
            raise HTTPException(status_code=409, detail="该会话没有挂起的提问请求")
        # 校验用服务端从 checkpoint 读回的问题定义：客户端回传的题目 / 候选项一律不信任。
        questions = pending_question_requests(
            agent,
            config,
            root=context.root,
            mode=settings.path_sanitize_mode,
        )
        try:
            inputs = answer_input(questions, body.model_dump())
        except QuestionValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ctx.resume_stream(
            thread_id,
            principal,
            agent,
            inputs,
            trace=body.trace,
            resume_label="提问已作答",
        )

    # ------------------------------------------------------------------ 中断与后台命令
    @router.post("/api/sessions/{thread_id}/stop")
    async def stop_session(thread_id: str, request: Request) -> dict[str, Any]:
        """中断当前一轮：停模型流、强杀正在执行的前台命令，并等它收尾。

        等待是接口语义的一部分：前端在停止后通常立刻发送新消息，如果这一轮还没
        退出，新消息会撞上同一会话的互斥（409）。超时也返回（``finished=false``），
        由前端提示"仍在停止中"。
        """
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        cancelled = ctx.runs.cancel(thread_id)
        finished = True
        if cancelled:
            finished = await anyio.to_thread.run_sync(
                ctx.runs.wait, thread_id, STOP_WAIT_SECONDS
            )
        return {"cancelled": cancelled, "finished": finished}

    @router.get("/api/sessions/{thread_id}/processes")
    def list_processes(thread_id: str, request: Request) -> list[dict[str, Any]]:
        """该会话登记过的后台命令（含已结束的，``running`` 标明状态）。"""
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        root = ctx.space(principal).workspace_root
        return [
            {
                **record.public(root),
                # 命令原文里可能有模型写下的物理路径：与其它接口同一套清洗规则。
                "command": sanitize_paths(
                    record.command,
                    root,
                    settings.path_sanitize_mode,
                    layer="stream.processes.command",
                ),
            }
            for record in background_registry.list(thread_id)
        ]

    @router.post("/api/sessions/{thread_id}/processes/{pid}/stop")
    def stop_process(thread_id: str, pid: int, request: Request) -> dict[str, Any]:
        """主动结束后台命令（连同它的子孙进程）。

        结束成功后给下一轮模型留一条通知（见 :mod:`server.notices`）：后台命令
        脱离事件流，不通知的话模型会以为 dev 服务器之类的进程还在跑。

        命令与 pid 由 :meth:`BackgroundRegistry.stop` 在删除记录的同一把锁内
        返回，不再先遍历 ``list()`` 再停：两次调用之间记录可能已被别处删除。
        通知是尽力而为的，构造失败不能让"已经停掉的进程"变成 500 响应。
        """
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        record = background_registry.stop(thread_id, pid)
        if record is None:
            raise HTTPException(status_code=404, detail="没有正在运行的后台命令")
        try:
            command = sanitize_paths(
                record.command,
                ctx.space(principal).workspace_root,
                settings.path_sanitize_mode,
                layer="stream.processes.command",
            )
            ctx.notices.push(thread_id, format_process_stopped(command, pid))
        except Exception:  # noqa: BLE001 - 通知不影响停止结果
            log.warning("后台命令结束通知生成失败", exc_info=True)
        return {"stopped": True, "pid": pid}

    return router
