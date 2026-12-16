"""轨迹只读查询 API。

所有会话级接口先走 ``require_thread``：跨用户与不存在统一 404。本模块只读
当前 principal 的 ``traces.db``。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from server.deps import ServerContext


def build_router(ctx: ServerContext) -> APIRouter:
    router = APIRouter()

    def _store(principal: str) -> Any:
        return ctx.traces.writer.pool.store_for(principal)

    def _capture() -> dict[str, Any]:
        return {
            **ctx.traces.status(),
            "part_max_bytes": ctx.traces.max_part_bytes,
        }

    @router.get("/api/sessions/{thread_id}/trace")
    def session_trace(
        thread_id: str,
        request: Request,
        before_seq: int | None = Query(default=None, ge=0),
        after_seq: int | None = Query(default=None, ge=0),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        if not ctx.traces.enabled:
            return {
                "thread_id": thread_id,
                "turns": [],
                "records": [],
                "has_more_before": False,
                "max_seq": 0,
                "running": False,
                "capture": _capture(),
            }
        store = _store(principal)
        records = store.get_records(
            thread_id, before_seq=before_seq, after_seq=after_seq, limit=limit
        )
        turns = store.list_turns(thread_id)
        has_more_before = bool(records) and store.has_records_before(thread_id, int(records[0]["seq"]))
        running = any(turn.get("status") in {"running", "waiting"} for turn in turns)
        return {
            "thread_id": thread_id,
            "turns": turns,
            "records": records,
            "has_more_before": has_more_before,
            "max_seq": store.max_seq(thread_id),
            "running": running,
            "capture": _capture(),
        }

    @router.get("/api/sessions/{thread_id}/trace/records/{record_id}")
    def trace_record(thread_id: str, record_id: str, request: Request) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        if not ctx.traces.enabled:
            raise HTTPException(status_code=404, detail="记录不存在")
        record = _store(principal).get_record(thread_id, record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="记录不存在")
        return record

    @router.get("/api/sessions/{thread_id}/trace/records/{record_id}/parts/{part}")
    def trace_part(
        thread_id: str, record_id: str, part: str, request: Request
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        if not ctx.traces.enabled:
            raise HTTPException(status_code=404, detail="part 不存在")
        content = _store(principal).get_part(thread_id, record_id, part)
        if content is None:
            raise HTTPException(status_code=404, detail="part 不存在")
        return {
            "thread_id": thread_id,
            "record_id": record_id,
            "part": part,
            "content": content["content"],
            "content_type": content["content_type"],
            "original_bytes": content["original_bytes"],
            "truncated": bool(content["truncated"]),
            "sha256": content["sha256"],
        }

    @router.get("/api/sessions/{thread_id}/trace/search")
    def trace_search(
        thread_id: str,
        request: Request,
        q: str = Query(min_length=1, max_length=500),
        limit: int = Query(default=200, ge=1, le=200),
    ) -> dict[str, Any]:
        principal = ctx.principal(request)
        ctx.require_thread(principal, thread_id)
        if not ctx.traces.enabled:
            return {"thread_id": thread_id, "query": q, "record_ids": []}
        ids = _store(principal).search_thread(thread_id, q, limit=limit)
        return {"thread_id": thread_id, "query": q, "record_ids": ids}

    return router
