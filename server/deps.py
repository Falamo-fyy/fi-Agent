"""路由共享的运行期上下文与跨路由辅助。

``create_app`` 只负责装配（配置校验、连接池、模型注册表、生命周期），把运行期
对象收进 :class:`ServerContext` 后交给各 router。router 模块不持有全局状态，
也不直接读环境变量；身份、工作区、会话归属校验都从这里出去，避免每条路由
各自实现一套边界。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from fiagent.session.cancellation import TurnCancellation
from fiagent.config import Settings
from fiagent.processes import registry as background_registry
from fiagent.orchestration.runtime import RuntimeContext
from fiagent.tracing.run import TraceRun, TraceService
from server import isolation, sessions, turn_stats
from server.compact_events import delete_thread_checkpoints
from server.limits import ConcurrencyGuard, TurnBudget, enforce_turn_budget
from server.model_profiles import (
    InvalidPrincipalError,
    ModelProfileStore,
    validate_principal,
)
from server.models import ModelRegistry
from server.notices import ThreadNotices
from server.runner import append_notes, iter_agent_events
from server.runs import ConcurrentTurn, RunRegistry
from server.sse import sse_response

#: 会话/消息不存在时的统一文案。跨用户访问与真的不存在返回同一个响应，
#: 避免通过状态码差异确认"某会话存在但无权访问"。
NOT_FOUND_MESSAGE = "会话不存在"

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ServerContext:
    """一次应用装配内所有 router 共享的依赖集合。

    ``user_space_for`` 与 ``checkpointer_for`` 由 ``create_app`` 注入：生产按
    principal 分配独立实例，测试可整体替换成假实现。
    """

    settings: Settings
    models: ModelRegistry
    profiles: ModelProfileStore
    runs: RunRegistry
    guard: ConcurrencyGuard
    notices: ThreadNotices
    user_space_for: Callable[[str], isolation.UserSpace]
    checkpointer_for: Callable[[str], Any]
    traces: TraceService

    # ------------------------------------------------------------------ 身份与空间
    def principal(self, request: Request) -> str:
        """取已校验的 principal；缺失即 401（不提供任何默认用户）。"""
        principal = getattr(request.state, "agent_principal", None)
        if not principal:
            raise HTTPException(status_code=401, detail="缺少已校验的用户身份")
        try:
            return validate_principal(principal)
        except InvalidPrincipalError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    def space(self, principal: str) -> isolation.UserSpace:
        """取（并按需创建）该用户的工作区与状态目录。"""
        space = self.user_space_for(principal)
        isolation.ensure_private_dir(space.workspace_root)
        isolation.ensure_private_dir(space.state_dir)
        return space

    def sessions_path(self, principal: str) -> Path:
        return self.space(principal).sessions_path

    def require_thread(self, principal: str, thread_id: str) -> None:
        """会话归属校验：形状不符或不在本用户注册表里，一律 404。

        不用 403：403 等于确认"这个会话存在"，会给越权探测提供有效信号。
        """
        if not isolation.thread_id_belongs_to(principal, thread_id):
            raise HTTPException(status_code=404, detail=NOT_FOUND_MESSAGE)
        if sessions.get_session(self.sessions_path(principal), thread_id) is None:
            raise HTTPException(status_code=404, detail=NOT_FOUND_MESSAGE)

    # ------------------------------------------------------------------ 运行上下文
    def context(
        self,
        thread_id: str,
        principal: str,
        cancellation: TurnCancellation | None = None,
        *,
        model: Any = None,
        model_id: str = "",
        compaction_model: Any = None,
        compaction_model_id: str = "",
        trace_run: TraceRun | None = None,
    ) -> tuple[RuntimeContext, dict[str, Any]]:
        """构造本次运行的上下文：**工作区与中断信号在这里注入**，不读全局默认值。

        ``model`` / ``model_id`` 供上下文压缩判定窗口使用（读 ``profile``）；
        ``compaction_model`` / ``compaction_model_id`` 是 ``COMPACTION_MODEL`` 的
        解析结果，自动压缩、overflow 补救与 /compact 共用。两对都显式传下来，
        压缩层因此不需要反向依赖模型注册表。
        """
        context = RuntimeContext(
            settings=self.settings,
            thread_id=thread_id,
            workspace_root=self.space(principal).workspace_root,
            cancellation=cancellation,
            model=model,
            model_id=model_id,
            compaction_model=compaction_model,
            compaction_model_id=compaction_model_id,
            trace_callbacks=[trace_run.callback] if trace_run is not None else None,
        )
        config: dict[str, Any] = {"configurable": context.configurable()}
        if trace_run is not None:
            config["callbacks"] = [trace_run.callback]
        return context, config

    def flush_background_notices(
        self, agent: Any, config: dict[str, Any], thread_id: str
    ) -> None:
        """把"用户结束了后台命令"的通知写进 checkpoint（``AIMessage``）。

        写入必须在会话互斥内、本轮启动前完成。写入走
        :func:`server.runner.append_notes`：形态约束（必须是 ``AIMessage``）与
        "审批挂起时不写"的保护与中断标记共用同一处实现。

        先 ``peek`` 后按条数 ``discard``：图停在审批 interrupt 上时写入会被跳过，
        通知必须留在缓冲里等下一次安全时机，而不是当场丢弃。
        """
        pending = self.notices.peek(thread_id)
        if not pending:
            return
        if append_notes(agent, config, pending):
            self.notices.discard(thread_id, len(pending))

    def resume_stream(
        self,
        thread_id: str,
        principal: str,
        agent: Any,
        inputs: Any,
        *,
        trace: bool = False,
        resume_label: str = "恢复执行",
    ) -> StreamingResponse:
        """审批 / 提问恢复的公共一轮：并发额度、会话互斥、预算与 SSE 生命周期。

        两条恢复链路只在"如何构造 ``inputs``"上不同，其余必须一致：恢复也是一轮
        运行，同样会与停止 / 新消息交错写同一份 checkpoint，不能省掉互斥登记。
        """
        self.guard.try_acquire(principal)
        run = None
        trace_run = None
        try:
            try:
                run = self.runs.begin(thread_id)
            except ConcurrentTurn as exc:
                raise HTTPException(
                    status_code=409,
                    detail="上一轮仍在停止中，请稍后再试",
                ) from exc

            trace_run = (
                self.traces.resume(principal, thread_id, label=resume_label) if trace else None
            )
            context, config = self.context(
                thread_id,
                principal,
                run.cancellation,
                trace_run=trace_run,
            )
            budget = TurnBudget(
                timeout_seconds=self.settings.agent_turn_timeout_seconds,
                max_tokens=self.settings.agent_turn_max_tokens,
                chars_per_token=self.settings.agent_token_chars_per_token,
            )
            events = enforce_turn_budget(
                iter_agent_events(agent, context, config, inputs),
                budget,
                on_limit=run.cancellation.cancel,
            )
            # 恢复的一轮同样要落模型 / 输出速度：模型标识按会话记住的值补齐
            events = turn_stats.annotate(
                events, path=self.sessions_path(principal), thread_id=thread_id
            )
            if trace_run is not None:
                events = self.traces.wrap(trace_run, events)

            def _finish() -> None:
                """流结束（正常 / 断开）时归还额度并注销本轮。"""
                self.guard.release(principal)
                self.runs.finish(run)

            return sse_response(
                events,
                on_finish=_finish,
                on_disconnect=run.cancellation.cancel,
            )
        except BaseException as exc:
            if trace_run is not None:
                try:
                    trace_run.finish(
                        "error",
                        error_code=type(exc).__name__,
                        error_message=str(exc),
                    )
                except Exception:  # noqa: BLE001 - trace 失败不能影响配额归还
                    log.warning("trace 异常收口失败", exc_info=True)
            if run is not None:
                self.runs.finish(run)
            self.guard.release(principal)
            raise

    # ------------------------------------------------------------------ 会话清理
    def purge_session_artifacts(self, principal: str, thread_id: str) -> None:
        """清掉某个会话在注册表之外的残留：后台命令、检查点、模型映射。

        注册表行由调用方删除（删除接口与数量裁剪删除的时机不同：前者先删行再
        清理，后者由 ``sessions.prune_to_limit`` 在事务内批量删行）。任何一步
        失败只记日志——注册表已删，会话不会重新出现在列表里，残留最多多占磁盘。
        """
        # 会话删了就不该再有它启动的后台命令在跑（日志文件随工作区保留）。
        background_registry.stop_thread(thread_id)
        self.traces.delete_thread(principal, thread_id)
        saver = self.checkpointer_for(principal)
        if saver is not None:
            try:
                delete_thread_checkpoints(self.settings, saver, thread_id)
            except (AttributeError, NotImplementedError):
                # 个别 checkpointer 不支持删除线程，忽略即可
                pass
            except Exception as exc:  # noqa: BLE001 - 注册表已删，检查点失败不回滚
                log.warning("删除会话检查点失败 thread=%s：%s", thread_id, exc)
        self.models.forget(thread_id, principal=principal)

    def enforce_session_cap(self, principal: str, *, keep: str) -> list[str]:
        """把该用户的会话数裁剪到 ``agent_session_max_per_user``，返回被删标识。

        裁剪在新建会话之后执行，因此刚创建的那条一定保留（``keep``）；同一
        进程内有轮次在跑的会话也不删——中断正在进行的回答比删除一个空闲会话
        代价更大，删除会顺延到下一个最早更新的会话。只有候选会话全部在跑时，
        数量才会短暂高于上限，下一轮后台清理会补删。

        裁剪失败只记日志，不让新建会话的请求失败：建立会话是用户可见动作，
        清理是副作用。
        """
        limit = self.settings.agent_session_max_per_user
        if limit <= 0:
            return []
        preserve = self.runs.active_thread_ids()
        preserve.add(keep)
        try:
            evicted = sessions.prune_to_limit(
                self.sessions_path(principal), limit, preserve=preserve
            )
        except Exception as exc:  # noqa: BLE001 - 清理失败不影响本次新建会话
            log.warning("会话数量裁剪失败 principal=%s：%s", principal, exc)
            return []
        for thread_id in evicted:
            self.purge_session_artifacts(principal, thread_id)
        if evicted:
            log.info(
                "会话数量已达上限（%s 条/用户），删除最早更新的会话：%s",
                limit,
                ", ".join(evicted),
            )
        return evicted
