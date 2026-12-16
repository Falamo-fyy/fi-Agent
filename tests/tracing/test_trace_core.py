"""Trace 核心单测：脱敏/截断、存储分页检索、callback、HTTP transport、队列降级。"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from fiagent.tracing.http import TraceTransport
from fiagent.tracing.redaction import redact_body_text, redact_headers, truncate_part
from fiagent.tracing.run import TraceService
from tests.support import ScriptedChatModel


def _service(tmp_path: Path, *, queue_size: int = 100) -> TraceService:
    def space_for(principal: str) -> SimpleNamespace:
        root = tmp_path / principal
        root.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(traces_db_path=root / "traces.db")

    return TraceService(
        enabled=True,
        max_part_bytes=1024,
        queue_size=queue_size,
        space_for=space_for,
    )


def test_redaction_and_truncation() -> None:
    assert redact_headers({"Authorization": "Bearer abc", "X-Test": "ok"}) == {"X-Test": "ok"}
    body = redact_body_text(b'{"api_key":"sk-1234567890","q":"hi"}', content_type="application/json")
    assert "sk-1234567890" not in body
    assert "[REDACTED]" in body
    part = truncate_part("中文" * 1000, 100)
    assert part["truncated"] is True
    assert part["original_bytes"] > 100
    assert part["content"].encode("utf-8").__len__() <= 100
    assert len(part["sha256"]) == 64


def test_callback_records_model_and_tools(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="查订单", model="openai:gpt-4o-mini")
        assert run is not None
        model = ScriptedChatModel(
            script=[
                AIMessage(
                    content="回答",
                    usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
                )
            ]
        )
        model.invoke([HumanMessage(content="hi")], config={"callbacks": [run.callback]})
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        records = store.get_records(
            "u1-abc12345", before_seq=None, after_seq=None, limit=50
        )
        ids = {record["record_id"] for record in records}
        assert "t1.user" in ids
        message = next(record for record in records if record["kind"] == "message")
        assert message["input_tokens"] == 10
        assert message["output_tokens"] == 3
    finally:
        service.shutdown()


def test_http_transport_attaches_raw_parts(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        handler = run.callback
        handler.on_chat_model_start(
            {},
            [[HumanMessage(content="hi")]],
            run_id="r1",
            invocation_params={"model": "gpt", "tools": [{"name": "shell"}]},
        )

        class Stream(httpx.SyncByteStream):
            def __iter__(self):
                yield b'{"ok":true}'

        client = httpx.Client(
            transport=TraceTransport(
                inner=httpx.MockTransport(
                    lambda _request: httpx.Response(
                        200, headers={"content-type": "application/json"}, stream=Stream()
                    )
                )
            )
        )
        response = client.post(
            "https://example.test/v1/chat",
            json={"api_key": "sk-1234567890", "q": "hi"},
        )
        assert response.json() == {"ok": True}
        handler.on_llm_end(
            ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="done",
                            usage_metadata={
                                "input_tokens": 5,
                                "output_tokens": 2,
                                "total_tokens": 7,
                            },
                        )
                    )
                ]
            ),
            run_id="r1",
        )
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        detail = store.get_record("u1-abc12345", "t1.s1.a1")
        assert detail is not None
        names = {part["part"] for part in detail["parts"]}
        assert "http_request" in names
        assert "http_response" in names
        request_part = store.get_part("u1-abc12345", "t1.s1.a1", "http_request")
        assert request_part is not None
        assert "sk-1234567890" not in request_part["content"]
    finally:
        service.shutdown()


def test_store_pagination_search_and_delete(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="唯一关键词", model="gpt")
        assert run is not None
        for index in range(5):
            run.record(
                record_id=f"t1.extra.{index}",
                data={
                    "kind": "context",
                    "status": "ok",
                    "label": "上下文",
                    "summary": f"第 {index} 条",
                    "started_at": time.time(),
                    "ended_at": time.time(),
                },
                parts=[("content", f"第 {index} 条", "text/plain")],
            )
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        latest = store.get_records("u1-abc12345", before_seq=None, after_seq=None, limit=3)
        assert len(latest) == 3
        assert latest[0]["seq"] < latest[-1]["seq"]
        older = store.get_records(
            "u1-abc12345", before_seq=latest[0]["seq"], after_seq=None, limit=10
        )
        assert older
        assert older[-1]["seq"] < latest[0]["seq"]
        assert store.search_thread("u1-abc12345", "唯一关键词") == ["t1.user"]
        store.delete_thread("u1-abc12345")
        assert store.get_records("u1-abc12345", before_seq=None, after_seq=None, limit=50) == []
    finally:
        service.shutdown()


def test_queue_drop_marks_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(tmp_path, queue_size=2)
    original = service.writer._apply

    def slow(op):  # noqa: ANN001
        time.sleep(0.05)
        return original(op)

    monkeypatch.setattr(service.writer, "_apply", slow)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        for index in range(20):
            run.record(
                record_id=f"t1.drop.{index}",
                data={"kind": "context", "status": "ok", "started_at": time.time()},
            )
        deadline = time.time() + 2
        while time.time() < deadline and service.writer.stats()["dropped"] == 0:
            time.sleep(0.01)
        assert service.writer.stats()["dropped"] > 0
        assert service.writer.flush(5)
        store = service.writer.pool.store_for("u1")
        turn = store.list_turns("u1-abc12345")[0]
        assert turn["incomplete"] == 1
        assert service.writer._dropped_turns == set()
    finally:
        service.shutdown()


def test_resume_continues_step_numbering(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        run.record(
            record_id="t1.s1.a1",
            data={
                "kind": "message",
                "step_index": 1,
                "attempt": 1,
                "status": "ok",
                "started_at": time.time(),
                "ended_at": time.time(),
            },
        )
        run.finish("waiting")
        assert service.writer.flush()
        resumed = service.resume("u1", "u1-abc12345", label="审批通过")
        assert resumed is not None
        assert resumed.turn_id == "t1"
        assert resumed.callback._step == 1
        resumed.callback.on_chat_model_start(
            {},
            [[HumanMessage(content="hi")]],
            run_id="r2",
            invocation_params={"model": "gpt"},
        )
        assert resumed.callback._current_step == 2
        resumed.callback.on_llm_end(
            ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="done",
                            usage_metadata={
                                "input_tokens": 1,
                                "output_tokens": 1,
                                "total_tokens": 2,
                            },
                        )
                    )
                ]
            ),
            run_id="r2",
        )
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        ids = {record["record_id"] for record in store.get_records(
            "u1-abc12345", before_seq=None, after_seq=None, limit=50
        )}
        assert "t1.s2.a1" in ids
    finally:
        service.shutdown()


def test_compaction_model_call_is_tagged_as_compacted(tmp_path: Path) -> None:
    from fiagent.compaction.strategy import CompactionRequest, SummaryCompactor

    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        model = ScriptedChatModel(script=[AIMessage(content="summary text")])
        SummaryCompactor().compact(
            CompactionRequest(
                model=model,
                messages=[HumanMessage(content="old history")],
                prompt="summarize",
                incremental=False,
                callbacks=[run.callback],
            )
        )
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        records = store.get_records("u1-abc12345", before_seq=None, after_seq=None, limit=50)
        compacted = [record for record in records if record["kind"] == "compacted"]
        assert compacted
        assert compacted[0]["status"] == "ok"
    finally:
        service.shutdown()


def test_waiting_turn_persists_status_and_resume_continues_same_turn(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        events = list(
            service.wrap(
                run,
                iter([{"type": "approval_required", "requests": [{"name": "shell"}]}]),
            )
        )
        assert events[-1]["type"] == "approval_required"
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        assert store.list_turns("u1-abc12345")[0]["status"] == "waiting"

        resumed = service.resume("u1", "u1-abc12345", label="审批通过")
        assert resumed is not None
        assert resumed.turn_id == "t1"
        assert resumed.turn_index == 1
    finally:
        service.shutdown()


def test_disabled_service_does_not_create_trace_db_or_start_writer(tmp_path: Path) -> None:
    service = _service(tmp_path)
    disabled = TraceService(
        enabled=False,
        max_part_bytes=1024,
        queue_size=100,
        space_for=service._space_for,
    )
    try:
        disabled.delete_thread("u1", "u1-abc12345")
        assert disabled.writer._thread is None
        assert not (tmp_path / "u1" / "traces.db").exists()
        assert disabled.begin_new("u1", "u1-abc12345", prompt="hi") is None
    finally:
        disabled.shutdown()
        service.shutdown()


def test_redaction_covers_prompt_tool_results_and_record_fields(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new(
            "u1",
            "u1-abc12345",
            prompt="我的 key 是 sk-ABCDEFGH12345678",
            model="gpt",
        )
        assert run is not None
        run.callback.on_tool_start(
            {"name": "file_view"},
            "",
            run_id="tool-1",
            inputs={"path": ".env"},
        )
        run.callback.on_tool_end("API_KEY=sk-ABCDEFGH12345678", run_id="tool-1")
        run.record(
            record_id="t1.extra",
            data={
                "kind": "context",
                "status": "ok",
                "summary": "token=plainsecret",
                "error_message": "Bearer abcdefghijk",
            },
            parts=[("content", "deployment=sk-ABCDEFGH12345678", "text/plain")],
        )
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        turn = store.list_turns("u1-abc12345")[0]
        assert "sk-ABCDEFGH12345678" not in turn["user_preview"]
        user_part = store.get_part("u1-abc12345", "t1.user", "content")
        assert user_part is not None
        assert "sk-ABCDEFGH12345678" not in user_part["content"]
        records = store.get_records("u1-abc12345", before_seq=None, after_seq=None, limit=50)
        tool_record = next(record for record in records if record["kind"] == "tool")
        tool_part = store.get_part("u1-abc12345", tool_record["record_id"], "result")
        assert tool_part is not None
        assert "sk-ABCDEFGH12345678" not in tool_part["content"]
        extra = store.get_record("u1-abc12345", "t1.extra")
        assert extra is not None
        assert "plainsecret" not in extra["summary"]
        assert "abcdefghijk" not in extra["error_message"]
        extra_part = store.get_part("u1-abc12345", "t1.extra", "content")
        assert extra_part is not None
        assert "sk-ABCDEFGH12345678" not in extra_part["content"]
    finally:
        service.shutdown()


def test_pending_tools_from_orchestration_wins_and_is_cleared(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        run = service.begin_new("u1", "u1-abc12345", prompt="hi", model="gpt")
        assert run is not None
        handler = run.callback
        handler.note_tools([{"name": "visible_tool", "description": "", "parameters": {}}])
        handler.on_chat_model_start(
            {},
            [[HumanMessage(content="hi")]],
            run_id="r1",
            invocation_params={
                "model": "gpt",
                "tools": [{"type": "function", "function": {"name": "stale_tool"}}],
            },
        )
        assert handler._pending_tools is None
        handler.on_llm_error(RuntimeError("boom"), run_id="r1")
        assert service.writer.flush()
        store = service.writer.pool.store_for("u1")
        records = store.get_records("u1-abc12345", before_seq=None, after_seq=None, limit=50)
        system = next(record for record in records if record["kind"] == "system")
        tools_part = store.get_part("u1-abc12345", system["record_id"], "tools")
        assert tools_part is not None
        assert "visible_tool" in tools_part["content"]
        assert "stale_tool" not in tools_part["content"]
    finally:
        service.shutdown()


def test_record_update_keeps_rowid_and_short_like_search_escapes(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        store = service.writer.pool.store_for("u1")
        base = {
            "thread_id": "u1-abc12345",
            "record_id": "r1",
            "turn_id": "t1",
            "kind": "message",
            "seq": 1,
            "started_at": 1.0,
        }
        store.upsert_record({**base, "status": "running"})
        conn = store.connect()
        try:
            rowid_before = conn.execute(
                "SELECT rowid FROM trace_record WHERE record_id='r1'"
            ).fetchone()[0]
        finally:
            conn.close()
        store.upsert_record({**base, "status": "ok"})
        conn = store.connect()
        try:
            rowid_after = conn.execute(
                "SELECT rowid FROM trace_record WHERE record_id='r1'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert rowid_before == rowid_after

        store.upsert_record(
            {
                "thread_id": "u1-abc12345",
                "record_id": "r2",
                "turn_id": "t1",
                "kind": "message",
                "seq": 2,
                "summary": "foo_bar 50%",
                "status": "ok",
            }
        )
        assert store.search_thread("u1-abc12345", "o_") == ["r2"]
        assert store.search_thread("u1-abc12345", "0%") == ["r2"]
    finally:
        service.shutdown()


def test_anthropic_trace_client_preserves_configured_timeout() -> None:
    from fiagent.config import Settings
    from fiagent.orchestration.factory import build_model
    from fiagent.tracing.http import TraceTransport2

    settings = Settings(
        _env_file=None,
        model="anthropic:claude-sonnet-4-5",
        model_api_key="test-key",
        model_timeout=12.5,
        trace_enabled=True,
    )
    model = build_model(settings)
    client = model._client
    assert client.timeout == 12.5
    assert isinstance(client._client._transport, TraceTransport2)
