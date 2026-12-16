"""一次会话运行的 Trace 会话对象与事件出口。

``TraceRun`` 提供给 callback 与 runner 使用；``TraceService`` 挂到
``ServerContext``，负责每用户 writer、turn 编号与事件投影。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .callback import TraceCallbackHandler
from .redaction import dumps_redacted, redact_text, redact_value, truncate_part
from .writer import TraceOp, TraceWriter

log = logging.getLogger(__name__)

#: turn 序号进程内缓存上限，避免已删会话长期占用内存。
MAX_TURN_INDEX_CACHE = 4096


@dataclass
class TraceRun:
    """单次 turn 的运行时句柄。"""

    service: "TraceService"
    principal: str
    thread_id: str
    turn_id: str
    turn_index: int
    model: str = ""
    resumed: bool = False
    _resume_records: int = field(default=0, init=False)
    _finished: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    callback: Any = field(init=False)

    def __post_init__(self) -> None:
        self.callback = TraceCallbackHandler(self)

    # ------------------------------------------------------------------ 命名
    def message_id(self, step: int, attempt: int) -> str:
        return f"{self.turn_id}.s{step}.a{attempt}"

    def system_id(self, index: int, step: int) -> str:
        return f"{self.turn_id}.system.s{step}.{index}.{uuid.uuid4().hex[:6]}"

    def tool_id(self, call_id: str, run_id: Any) -> str:
        suffix = call_id or str(run_id).replace("-", "")[:24]
        return f"{self.turn_id}.call.{suffix}"

    def compaction_call_id(self, index: int) -> str:
        return f"{self.turn_id}.compact.call.{index}.{uuid.uuid4().hex[:6]}"

    def next_resume_id(self) -> str:
        with self._lock:
            self._resume_records += 1
            return f"{self.turn_id}.resume.{self._resume_records}.{uuid.uuid4().hex[:6]}"

    def max_step(self) -> int:
        try:
            return self.service.writer.pool.store_for(self.principal).max_step(
                self.thread_id, self.turn_id
            )
        except Exception:
            return 0

    def unique_record_id(self, prefix: str) -> str:
        return f"{self.turn_id}.{prefix}.{int(time.time() * 1000)}.{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------ 写入
    def record(
        self,
        *,
        record_id: str,
        data: dict[str, Any],
        parts: list[tuple[str, str, str]] | None = None,
    ) -> None:
        payload = {
            **redact_value(data),
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "record_id": record_id,
        }
        prepared = [self._prepare_part(part) for part in (parts or [])]
        if prepared:
            payload["parts"] = prepared
        self.service.writer.submit(TraceOp("record", self.principal, payload))

    def part(self, record_id: str, part: str, content: str, content_type: str = "text/plain") -> None:
        if content is None:
            return
        prepared = self._prepare_part((part, content, content_type))
        self.service.writer.submit(
            TraceOp(
                "part",
                self.principal,
                {
                    "thread_id": self.thread_id,
                    "turn_id": self.turn_id,
                    "record_id": record_id,
                    **prepared,
                },
            )
        )

    def _prepare_part(self, part: tuple[str, str, str]) -> dict[str, Any]:
        name, content, content_type = part
        # 所有 part 在写入前统一脱敏，调用点不需要各自记得处理。
        text = redact_text("" if content is None else str(content))
        truncated = truncate_part(text, self.service.max_part_bytes)
        return {
            "part": name,
            "content": truncated["content"],
            "content_type": content_type,
            "original_bytes": truncated["original_bytes"],
            "truncated": truncated["truncated"],
            "sha256": truncated["sha256"],
        }

    def event(self, event_type: str, payload: dict[str, Any], *, record_id: str | None = None) -> None:
        try:
            seq = self.service.writer.pool.store_for(self.principal).max_seq(self.thread_id)
        except Exception:
            seq = 0
        self.service.writer.submit(
            TraceOp(
                "event",
                self.principal,
                {
                    "thread_id": self.thread_id,
                    "turn_id": self.turn_id,
                    "record_id": record_id,
                    "seq": seq,
                    "event_type": event_type,
                    "payload": redact_value(payload),
                },
            )
        )

    def get_meta(self, key: str) -> str | None:
        try:
            return self.service.writer.pool.store_for(self.principal).get_meta(self.thread_id, key)
        except Exception:
            return None

    def set_meta(self, key: str, value: str) -> None:
        self.service.writer.submit(
            TraceOp(
                "meta",
                self.principal,
                {
                    "thread_id": self.thread_id,
                    "turn_id": self.turn_id,
                    "key": key,
                    "value": value,
                },
            )
        )

    def finish(
        self,
        status: str,
        *,
        error_code: str = "",
        error_message: str = "",
        model: str = "",
    ) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
        self.service.writer.submit(
            TraceOp(
                "turn",
                self.principal,
                {
                    "thread_id": self.thread_id,
                    "turn_id": self.turn_id,
                    "turn_index": self.turn_index,
                    "status": status,
                    "ended_at": time.time(),
                    "error_code": error_code,
                    "error_message": redact_text(error_message)[:2000],
                    "model": model or self.model,
                },
            ),
            required=True,
        )


class TraceService:
    """每用户 Trace 服务的装配入口。"""

    def __init__(
        self,
        *,
        enabled: bool,
        max_part_bytes: int,
        queue_size: int,
        space_for: Callable[[str], Any],
    ) -> None:
        self.enabled = bool(enabled)
        self.max_part_bytes = max(1, int(max_part_bytes))
        self.writer = TraceWriter(space_for=space_for, queue_size=queue_size)
        self._space_for = space_for
        self._next_indices: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 生命周期
    def shutdown(self) -> None:
        self.writer.shutdown()

    def status(self) -> dict[str, Any]:
        return {"enabled": self.enabled, **self.writer.stats()}

    def delete_thread(self, principal: str, thread_id: str) -> None:
        with self._lock:
            self._next_indices.pop((principal, thread_id), None)
        if not self.enabled:
            return
        self.writer.submit(
            TraceOp("delete_thread", principal, {"thread_id": thread_id}),
            required=True,
        )

    # ------------------------------------------------------------------ 创建 turn
    def _next_index(self, principal: str, thread_id: str) -> int:
        key = (principal, thread_id)
        with self._lock:
            cached = self._next_indices.get(key)
            if cached is not None:
                self._next_indices.move_to_end(key)
                value = cached + 1
            else:
                value = self.writer.pool.store_for(principal).next_turn_index(thread_id)
            self._next_indices[key] = value
            while len(self._next_indices) > MAX_TURN_INDEX_CACHE:
                self._next_indices.popitem(last=False)
            return value

    def begin_new(
        self,
        principal: str,
        thread_id: str,
        *,
        prompt: str,
        model: str = "",
    ) -> TraceRun | None:
        if not self.enabled:
            return None
        try:
            return self._begin_new(principal, thread_id, prompt=prompt, model=model)
        except Exception as exc:  # noqa: BLE001 - trace 失败绝不能影响主链路
            log.warning("trace turn 创建失败 thread=%s：%s", thread_id, exc)
            return None

    def _begin_new(
        self,
        principal: str,
        thread_id: str,
        *,
        prompt: str,
        model: str = "",
    ) -> TraceRun | None:
        index = self._next_index(principal, thread_id)
        turn_id = f"t{index}"
        run = TraceRun(
            service=self,
            principal=principal,
            thread_id=thread_id,
            turn_id=turn_id,
            turn_index=index,
            model=model,
        )
        self.writer.submit(
            TraceOp(
                "turn",
                principal,
                {
                    "thread_id": thread_id,
                    "turn_id": turn_id,
                    "turn_index": index,
                    "status": "running",
                    "started_at": time.time(),
                    "model": model,
                    "user_preview": _preview(prompt),
                    "incomplete": 0,
                },
            ),
            required=True,
        )
        run.record(
            record_id=f"{turn_id}.user",
            data={
                "kind": "user",
                "status": "ok",
                "label": "用户",
                "summary": _preview(prompt),
                "started_at": time.time(),
                "ended_at": time.time(),
            },
            parts=[("content", prompt, "text/plain")],
        )
        return run

    def resume(
        self,
        principal: str,
        thread_id: str,
        *,
        label: str,
    ) -> TraceRun | None:
        if not self.enabled:
            return None
        try:
            return self._resume(principal, thread_id, label=label)
        except Exception as exc:  # noqa: BLE001 - trace 失败绝不能影响主链路
            log.warning("trace turn 恢复失败 thread=%s：%s", thread_id, exc)
            return None

    def _resume(
        self,
        principal: str,
        thread_id: str,
        *,
        label: str,
    ) -> TraceRun | None:
        store = self.writer.pool.store_for(principal)
        waiting = store.latest_waiting_turn(thread_id)
        if waiting is not None:
            run = TraceRun(
                service=self,
                principal=principal,
                thread_id=thread_id,
                turn_id=str(waiting["turn_id"]),
                turn_index=int(waiting["turn_index"]),
                model=str(waiting.get("model") or ""),
                resumed=True,
            )
        else:
            index = self._next_index(principal, thread_id)
            run = TraceRun(
                service=self,
                principal=principal,
                thread_id=thread_id,
                turn_id=f"t{index}",
                turn_index=index,
                resumed=True,
            )
            self.writer.submit(
                TraceOp(
                    "turn",
                    principal,
                    {
                        "thread_id": thread_id,
                        "turn_id": run.turn_id,
                        "turn_index": index,
                        "status": "running",
                        "started_at": time.time(),
                        "incomplete": 0,
                    },
                ),
                required=True,
            )
        self.writer.submit(
            TraceOp(
                "turn",
                principal,
                {
                    "thread_id": thread_id,
                    "turn_id": run.turn_id,
                    "turn_index": run.turn_index,
                    "status": "running",
                    "clear_ended_at": True,
                },
            ),
            required=True,
        )
        run.record(
            record_id=run.next_resume_id(),
            data={
                "kind": "context",
                "status": "ok",
                "label": "恢复",
                "summary": label,
                "started_at": time.time(),
                "ended_at": time.time(),
            },
            parts=[("content", label, "text/plain")],
        )
        return run

    # ------------------------------------------------------------------ 事件出口
    def wrap(self, run: TraceRun, events: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        status = "running"
        compactions = 0
        contexts = 0
        approvals = 0
        try:
            for event in events:
                try:
                    event_type = event.get("type")
                    if event_type == "compaction":
                        compactions += 1
                        self._on_compaction(run, compactions, event)
                    elif event_type == "skill":
                        contexts += 1
                        self._on_skill(run, contexts, event)
                    elif event_type in {"approval_required", "question_required"}:
                        approvals += 1
                        self._on_approval(run, approvals, event, auto=False)
                        status = "waiting"
                        run.finish("waiting")
                        self._flush_quietly()
                    elif event_type == "done":
                        status = "done"
                        run.finish("done")
                        self._flush_quietly()
                    elif event_type == "aborted":
                        status = "aborted"
                        run.finish("aborted")
                        self._flush_quietly()
                    elif event_type == "error":
                        status = "error"
                        run.finish(
                            "error",
                            error_code="AgentError",
                            error_message=str(event.get("message") or ""),
                        )
                        self._on_error(run, str(event.get("message") or ""))
                        self._flush_quietly()
                except Exception:  # noqa: BLE001 - trace 投影失败不能影响事件流
                    log.warning("trace 事件记录失败", exc_info=True)
                yield event
        except BaseException as exc:
            run.finish("error", error_code=type(exc).__name__, error_message=str(exc))
            raise
        finally:
            if status == "running":
                run.finish("aborted")
                self._flush_quietly()

    def _flush_quietly(self) -> None:
        """终态事件前把已提交的写操作落库，避免 UI 立刻查询时少最后几条。

        只在 turn 收尾/挂起时等待；token 流期间不 flush，保持旁路非阻塞。
        """
        try:
            self.writer.flush(timeout=2.0)
        except Exception:
            return

    def _on_compaction(self, run: TraceRun, index: int, event: dict[str, Any]) -> None:
        summary = str(event.get("summary") or event.get("message") or "上下文已压缩")
        payload = {key: value for key, value in event.items() if key != "summary"}
        run.record(
            record_id=run.unique_record_id("compact"),
            data={
                "kind": "compacted",
                "status": "error" if event.get("status") == "failed" else "ok",
                "label": "压缩",
                "summary": summary[:200],
                "started_at": time.time(),
                "ended_at": time.time(),
                "error_message": str(event.get("message") or "") if event.get("status") == "failed" else "",
            },
            parts=[
                ("summary", str(event.get("summary") or ""), "text/markdown"),
                ("meta", dumps_redacted(payload, indent=2), "application/json"),
            ],
        )

    def _on_skill(self, run: TraceRun, index: int, event: dict[str, Any]) -> None:
        name = str(event.get("name") or "skill")
        run.record(
            record_id=run.unique_record_id("context"),
            data={
                "kind": "context",
                "status": "ok",
                "label": "Skill",
                "summary": f"{name}: {event.get('description') or ''}"[:200],
                "started_at": time.time(),
                "ended_at": time.time(),
            },
            parts=[("content", dumps_redacted(event, indent=2), "application/json")],
        )

    def _on_approval(
        self, run: TraceRun, index: int, event: dict[str, Any], *, auto: bool
    ) -> None:
        requests = event.get("requests") or []
        names = ", ".join(str(item.get("name") or "tool") for item in requests[:3])
        if event.get("type") == "question_required":
            label = "提问"
            summary = "等待用户回答"
        elif auto:
            label = "自动批准"
            summary = f"自动批准：{names}"
        else:
            label = "审批"
            summary = f"等待审批：{names}"
        run.record(
            record_id=run.unique_record_id("approval"),
            data={
                "kind": "approval",
                "status": "ok" if auto else "waiting",
                "label": label,
                "summary": summary[:200],
                "started_at": time.time(),
                "ended_at": time.time() if auto else None,
            },
            parts=[("request", dumps_redacted(event, indent=2), "application/json")],
        )

    def _on_error(self, run: TraceRun, message: str) -> None:
        run.record(
            record_id=run.unique_record_id("error"),
            data={
                "kind": "message",
                "status": "error",
                "label": "错误",
                "summary": message[:200],
                "error_message": message[:2000],
                "started_at": time.time(),
                "ended_at": time.time(),
            },
            parts=[("error", message, "text/plain")],
        )


def _preview(text: str, limit: int = 200) -> str:
    line = " ".join(redact_text(text or "").split())
    return line[:limit]
