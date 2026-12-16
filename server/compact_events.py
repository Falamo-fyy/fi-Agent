"""``/compact`` 的事件流与检查点清理：对话协议层用到的两个纯逻辑函数。"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from fiagent.compaction.service import bind_compaction_service
from fiagent.compaction.store import LangGraphHistoryStore
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext

#: ``/compact`` 跳过压缩时的用户可见说明（按原因码）。
COMPACT_SKIP_TEXT: dict[str, str] = {
    "empty_history": "当前会话还没有历史，无需压缩。",
    "nothing_to_compress": "当前历史不足一轮，无需压缩。",
    "pending_interrupt": "会话正在等待审批或回答，请先处理挂起的请求再压缩。",
    "history_unavailable": "读取会话历史失败，本次未压缩。",
}


def compact_events(
    settings: Settings,
    *,
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """``/compact`` 的事件流：一次手动压缩 + 明确的收尾文本。

    与自动压缩共用同一个服务入口（``trigger="manual"``），因此判定之外的流程
    （切分、模板、重试、缩比、注入）完全一致，不存在第二条实现。会话模型与
    压缩专用模型都取自上下文（装配层已解析并缓存），本函数不接触模型注册表。
    """
    service = bind_compaction_service(settings)
    outcome = service.compact(
        LangGraphHistoryStore(agent, config),
        model=context.model,
        model_id=context.model_id,
        summary_model=context.compaction_model,
        summary_model_id=context.compaction_model_id,
        trigger="manual",
        callbacks=getattr(context, "trace_callbacks", None),
    )
    yield outcome.event()
    if outcome.compacted:
        yield {"type": "done", "content": outcome.message}
        return
    if outcome.status == "skipped":
        yield {
            "type": "done",
            "content": COMPACT_SKIP_TEXT.get(outcome.reason, f"本次未压缩：{outcome.reason}"),
        }
        return
    yield {"type": "error", "message": outcome.message or f"压缩失败：{outcome.reason}"}


def delete_thread_checkpoints(settings: Settings, checkpointer: Any, thread_id: str) -> None:
    """删除某个会话的全部检查点。

    ``postgres`` 用 ``prune(strategy="delete")``：它在**一个事务**里同时删除
    ``checkpoints`` / ``checkpoint_blobs`` / ``checkpoint_writes``，不会留下孤儿
    blob/write；``delete_thread`` 虽然也删三张表，但这里统一走 prune，便于和
    手动清理脚本保持同一套语义。其它后端沿用 ``delete_thread``。
    """
    if settings.checkpointer_type == "postgres":
        checkpointer.prune([thread_id], strategy="delete")
    else:
        checkpointer.delete_thread(thread_id)
