"""LangChain callback：模型 / 工具 run 的事实记录。

``run_inline=True`` 保证回调与模型调用同线程同步执行，HTTP transport 才能通过
contextvars 栈把原始交换挂到正确的模型 run 上。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, SystemMessage

from fiagent.orchestration.messages import reasoning_of, text_of

from .http import HttpSink, pop_sink, push_sink
from .redaction import dumps_redacted, redact_body_text, redact_headers, redact_text


def _message_to_dict(message: BaseMessage) -> dict[str, Any]:
    """把消息收敛成可 JSON 化的请求快照。"""
    data: dict[str, Any] = {
        "type": getattr(message, "type", type(message).__name__),
        "content": getattr(message, "content", ""),
    }
    for field in ("name", "id", "tool_call_id", "tool_calls"):
        value = getattr(message, field, None)
        if value:
            data[field] = value
    additional = getattr(message, "additional_kwargs", None)
    if additional:
        data["additional_kwargs"] = additional
    return data


def _messages_text(messages: list[BaseMessage]) -> str:
    return dumps_redacted([_message_to_dict(message) for message in messages], indent=2)


def _first_line(text: str, limit: int = 160) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line[:limit]


class TraceCallbackHandler(BaseCallbackHandler, HttpSink):
    """单次 turn 的 callbacks 处理器。"""

    run_inline = True

    def __init__(self, run: Any) -> None:
        super().__init__()
        self.run = run
        self._models: dict[str, dict[str, Any]] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._step = run.max_step()
        self._current_step = self._step
        self._current_attempt = 0
        self._pending_retry = False
        self._compaction_calls = 0
        self._http_counters: dict[str, int] = {}
        self._system_hash: str | None = run.get_meta("system_hash")
        self._system_records = 0
        # 只保留最近一次中间件投递的工具 Schema：同一轮的模型调用是串行的，
        # 每次调用开始前由编排层覆盖，回调开始时消费并清空，不会跨调用残留。
        self._pending_tools: list[dict[str, Any]] | None = None
        self._tools_lock = threading.Lock()
        self._orphan_http: str | None = None

    def note_tools(self, tools: list[dict[str, Any]]) -> None:
        """由编排层在模型调用前投递最终工具 Schema。"""
        with self._tools_lock:
            self._pending_tools = list(tools)

    # ------------------------------------------------------------------ 模型
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        params = kwargs.get("invocation_params") or {}
        metadata = metadata or {}
        tags = tags or []
        model = str(
            params.get("model")
            or params.get("model_name")
            or metadata.get("ls_model_name")
            or serialized.get("name")
            or ""
        )
        batch = messages[0] if messages else []
        system_text = ""
        for message in batch:
            if isinstance(message, SystemMessage):
                system_text = text_of(message)
                break
        with self._tools_lock:
            pending_tools = self._pending_tools
            self._pending_tools = None
        tools = (
            pending_tools
            if pending_tools is not None
            else (params.get("tools") or params.get("bound_tools") or [])
        )
        fingerprint = hashlib.sha256(
            (system_text + "\n" + json.dumps(tools, ensure_ascii=False, sort_keys=True, default=str)).encode(
                "utf-8"
            )
        ).hexdigest() if (system_text or tools) else ""

        compaction = "trace_compaction" in tags
        if compaction:
            self._compaction_calls += 1
            record_id = self.run.compaction_call_id(self._compaction_calls)
            kind = "compacted"
            step_index = None
            attempt = None
            label = "压缩摘要"
        else:
            if self._pending_retry and self._current_step:
                step_index = self._current_step
                attempt = self._current_attempt + 1
            else:
                step_index = self._step + 1
                attempt = 1
            self._step = max(self._step, step_index)
            self._current_step = step_index
            self._current_attempt = attempt
            self._pending_retry = False
            record_id = self.run.message_id(step_index, attempt)
            kind = "message"
            label = model or "模型请求"

        if fingerprint and fingerprint != self._system_hash and not compaction:
            self._emit_system_record(fingerprint, system_text, tools, step_index, model)

        parts: list[tuple[str, str, str]] = [
            ("request", _messages_text(batch), "application/json"),
            ("params", dumps_redacted(params, indent=2), "application/json"),
        ]
        self.run.record(
            record_id=record_id,
            data={
                "kind": kind,
                "step_index": step_index,
                "attempt": attempt,
                "status": "running",
                "label": label,
                "summary": _first_line(text_of(batch[-1])) if batch else label,
                "model": model,
                "started_at": time.time(),
            },
            parts=parts,
        )
        self._models[str(run_id)] = {
            "record_id": record_id,
            "started": time.monotonic(),
            "started_at": time.time(),
            "first_token": None,
            "compaction": compaction,
            "model": model,
        }
        push_sink(self)

    def on_llm_new_token(self, token: str, *, run_id: Any, **kwargs: Any) -> None:
        state = self._models.get(str(run_id))
        if state is None or state["first_token"] is not None:
            return
        state["first_token"] = time.monotonic()

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        state = self._models.pop(str(run_id), None)
        try:
            pop_sink()
        except Exception:
            pass
        if state is None:
            return
        record_id = state["record_id"]
        generation = None
        try:
            generations = getattr(response, "generations", None) or []
            if generations:
                generation = generations[0][0]
        except Exception:
            generation = None
        message = getattr(generation, "message", None)
        output = text_of(message) if message is not None else (
            getattr(generation, "text", "") if generation is not None else ""
        )
        thinking = reasoning_of(message) if message is not None else ""
        usage = getattr(message, "usage_metadata", None) if message is not None else None
        usage = usage if isinstance(usage, dict) else {}
        response_metadata = getattr(message, "response_metadata", None) if message is not None else {}
        response_metadata = response_metadata if isinstance(response_metadata, dict) else {}
        input_details = usage.get("input_token_details") or {}
        output_details = usage.get("output_token_details") or {}
        cache_read = _first_int(
            input_details.get("cache_read"),
            input_details.get("cache_read_input_tokens"),
            response_metadata.get("cache_read_input_tokens"),
        )
        cache_write = _first_int(
            input_details.get("cache_creation"),
            input_details.get("cache_write"),
            input_details.get("cache_creation_input_tokens"),
        )
        reasoning_tokens = _first_int(
            output_details.get("reasoning"),
            output_details.get("reasoning_tokens"),
            usage.get("reasoning_tokens"),
        )
        finish_reason = ""
        if generation is not None:
            info = getattr(generation, "generation_info", None) or {}
            if isinstance(info, dict):
                finish_reason = str(info.get("finish_reason") or "")
        if not finish_reason:
            finish_reason = str(
                response_metadata.get("stop_reason") or response_metadata.get("finish_reason") or ""
            )
        tool_calls = getattr(message, "tool_calls", None) or []
        parts: list[tuple[str, str, str]] = []
        if output:
            parts.append(("output", output, "text/markdown"))
        if thinking:
            parts.append(("thinking", thinking, "text/markdown"))
        if tool_calls:
            parts.append(("tool_calls", dumps_redacted(tool_calls, indent=2), "application/json"))
        ended = time.monotonic()
        ttft_ms = (
            int(round((state["first_token"] - state["started"]) * 1000))
            if state["first_token"] is not None
            else None
        )
        self.run.record(
            record_id=record_id,
            data={
                "status": "ok",
                "ended_at": time.time(),
                "ttft_ms": ttft_ms,
                "duration_ms": int(round((ended - state["started"]) * 1000)),
                "input_tokens": _first_int(usage.get("input_tokens")),
                "cache_read_tokens": cache_read,
                "cache_write_tokens": cache_write,
                "output_tokens": _first_int(usage.get("output_tokens")),
                "reasoning_tokens": reasoning_tokens,
                "usage_estimated": 0,
                "finish_reason": finish_reason,
                "summary": _first_line(output) or ("仅工具调用" if tool_calls else state["model"]),
            },
            parts=parts,
        )

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        state = self._models.pop(str(run_id), None)
        try:
            pop_sink()
        except Exception:
            pass
        if state is None:
            return
        self._pending_retry = not state.get("compaction")
        self.run.record(
            record_id=state["record_id"],
            data={
                "status": "error",
                "ended_at": time.time(),
                "duration_ms": int(round((time.monotonic() - state["started"]) * 1000)),
                "error_code": type(error).__name__,
                "error_message": redact_text(str(error)),
                "summary": f"{type(error).__name__}: {redact_text(str(error))}"[:200],
            },
        )

    def _emit_system_record(
        self,
        fingerprint: str,
        system_text: str,
        tools: Any,
        step_index: int,
        model: str,
    ) -> None:
        self._system_records += 1
        record_id = self.run.system_id(self._system_records, step_index)
        initial = self._system_hash is None
        parts = [
            ("system", system_text or "(none)", "text/markdown"),
            ("tools", dumps_redacted(tools, indent=2), "application/json"),
        ]
        self.run.record(
            record_id=record_id,
            data={
                "kind": "system",
                "step_index": step_index,
                "status": "ok",
                "label": "系统",
                "summary": "初始系统提示词" if initial else "系统提示词/工具目录已更新",
                "model": model,
                "started_at": time.time(),
                "ended_at": time.time(),
            },
            parts=parts,
        )
        self._system_hash = fingerprint
        self.run.set_meta("system_hash", fingerprint)

    # ------------------------------------------------------------------ 工具
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = str(serialized.get("name") or (metadata or {}).get("tool_name") or "tool")
        call_id = str(kwargs.get("tool_call_id") or "")
        record_id = self.run.tool_id(call_id, run_id)
        kind = "subtool" if str(parent_run_id) in self._tools else "tool"
        params = inputs if inputs is not None else input_str
        preview = _first_line(
            dumps_redacted(params) if not isinstance(params, str) else params, 120
        )
        self._tools[str(run_id)] = {"record_id": record_id, "started": time.monotonic()}
        self._pending_retry = False
        self.run.record(
            record_id=record_id,
            data={
                "kind": kind,
                "status": "running",
                "label": name,
                "summary": f"{name} {preview}".strip()[:200],
                "tool_name": name,
                "call_id": call_id,
                "parent_id": str(parent_run_id) if parent_run_id else "",
                "started_at": time.time(),
            },
            parts=[("args", dumps_redacted(params, indent=2), "application/json")],
        )

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        state = self._tools.pop(str(run_id), None)
        if state is None:
            return
        content = text_of(output) if hasattr(output, "content") else str(output)
        self.run.record(
            record_id=state["record_id"],
            data={
                "status": "ok",
                "ended_at": time.time(),
                "duration_ms": int(round((time.monotonic() - state["started"]) * 1000)),
                "summary": _first_line(content) or "工具执行完成",
            },
            parts=[("result", content, "text/plain")],
        )

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        state = self._tools.pop(str(run_id), None)
        if state is None:
            return
        message = redact_text(str(error))
        self.run.record(
            record_id=state["record_id"],
            data={
                "status": "error",
                "ended_at": time.time(),
                "duration_ms": int(round((time.monotonic() - state["started"]) * 1000)),
                "error_code": type(error).__name__,
                "error_message": message,
                "summary": f"{type(error).__name__}: {message}"[:200],
            },
            parts=[("result", message, "text/plain")],
        )

    # ------------------------------------------------------------------ HTTP sink
    def _http_record(self) -> str | None:
        if self._models:
            return next(reversed(self._models.values()))["record_id"]
        # 没有活动模型 run 的 HTTP 交换（例如压缩 / 测试直接发请求）单独记一条，
        # 不能静默丢掉，否则排查时无法解释网络行为。
        if self._orphan_http is None:
            self._orphan_http = self.run.unique_record_id("http")
            self.run.record(
                record_id=self._orphan_http,
                data={
                    "kind": "context",
                    "status": "running",
                    "label": "HTTP",
                    "summary": "孤儿 HTTP 请求",
                    "started_at": time.time(),
                },
            )
        return self._orphan_http

    def http_request_started(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        started_at: float,
    ) -> None:
        record_id = self._http_record()
        if record_id is None:
            return
        count = self._http_counters.get(record_id, 0) + 1
        self._http_counters[record_id] = count
        suffix = "" if count == 1 else f"_{count}"
        self.run.part(
            record_id,
            f"http_request{suffix}",
            redact_body_text(body, content_type=headers.get("content-type", "")),
            "application/json",
        )
        meta = {
            "method": method,
            "url": url,
            "headers": redact_headers(headers),
            "started_at": started_at,
        }
        self.run.part(record_id, f"http_request_meta{suffix}", dumps_redacted(meta, indent=2), "application/json")

    def http_response_finished(
        self,
        *,
        status_code: int,
        headers: dict[str, str],
        body: bytes,
        duration_ms: int,
    ) -> None:
        record_id = self._http_record()
        if record_id is None:
            return
        count = self._http_counters.get(record_id, 1)
        suffix = "" if count == 1 else f"_{count}"
        self.run.part(
            record_id,
            f"http_response{suffix}",
            redact_body_text(body, content_type=headers.get("content-type", "")),
            "application/json" if "json" in headers.get("content-type", "").lower() else "text/plain",
        )
        meta = {"status": status_code, "headers": redact_headers(headers), "duration_ms": duration_ms}
        self.run.part(record_id, f"http_response_meta{suffix}", dumps_redacted(meta, indent=2), "application/json")
        if self._orphan_http == record_id:
            self.run.record(
                record_id=record_id,
                data={
                    "status": "ok",
                    "ended_at": time.time(),
                    "duration_ms": duration_ms,
                    "summary": f"HTTP {status_code} · {duration_ms}ms",
                },
            )
            self._orphan_http = None


def _first_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
    return None
