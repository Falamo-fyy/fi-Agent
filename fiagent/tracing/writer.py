"""有界、单线程的 Trace 写入器。

设计约束：

* 主链路只做 ``put_nowait``；队列满立即丢弃并计数，不阻塞 token 流；
* 单线程串行写 SQLite，保证同一会话的 ``seq`` 单调；
* 写失败只记日志并累加 ``errors``，绝不向调用方抛异常；
* 每个 principal 独立 ``traces.db``，由注入的 ``space_for`` 给出路径。
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .store import TraceStore

log = logging.getLogger(__name__)

#: 队列哨兵。
_STOP = object()


@dataclass(frozen=True)
class TraceOp:
    """一条待落库操作。"""

    kind: str
    principal: str
    data: dict[str, Any] = field(default_factory=dict)
    event: threading.Event | None = None


class TraceStorePool:
    """按 principal 缓存 ``TraceStore``（每个 store 对应一个 traces.db）。"""

    def __init__(self, space_for: Callable[[str], Any]) -> None:
        self._space_for = space_for
        self._stores: dict[str, TraceStore] = {}
        self._lock = threading.Lock()

    def store_for(self, principal: str) -> TraceStore:
        with self._lock:
            store = self._stores.get(principal)
            if store is None:
                space = self._space_for(principal)
                store = TraceStore(space.traces_db_path)
                self._stores[principal] = store
            return store


class TraceWriter:
    """单后台线程的写入器。"""

    def __init__(
        self,
        *,
        space_for: Callable[[str], Any],
        queue_size: int = 10_000,
    ) -> None:
        self.pool = TraceStorePool(space_for)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stopped = False
        self._dropped = 0
        self._written = 0
        self._errors = 0
        self._dropped_turns: set[tuple[str, str, str]] = set()

    # ------------------------------------------------------------------ 生命周期
    def _ensure_thread(self) -> None:
        with self._lock:
            if self._stopped:
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="fiagent-trace-writer", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                assert isinstance(item, TraceOp)
                if item.kind == "flush":
                    self._drain_dropped_marks()
                    if item.event is not None:
                        item.event.set()
                    continue
                self._apply(item)
                with self._lock:
                    self._written += 1
                self._drain_dropped_marks()
            except Exception:  # noqa: BLE001 - trace 写入失败不能影响主流程
                with self._lock:
                    self._errors += 1
                log.warning("trace 写入失败 kind=%s", getattr(item, "kind", "?"), exc_info=True)
            finally:
                self._queue.task_done()

    def _apply(self, op: TraceOp) -> None:
        store = self.pool.store_for(op.principal)
        data = op.data
        if op.kind == "turn":
            store.upsert_turn(data)
        elif op.kind == "record":
            seq = store.upsert_record(data)
            for part in data.get("parts", []) or []:
                store.upsert_part(
                    thread_id=data["thread_id"],
                    record_id=data["record_id"],
                    part=part["part"],
                    content=part["content"],
                    content_type=part.get("content_type", "text/plain"),
                    original_bytes=part["original_bytes"],
                    truncated=part["truncated"],
                    sha256=part["sha256"],
                )
            store.append_event(
                thread_id=data["thread_id"],
                turn_id=data["turn_id"],
                record_id=data["record_id"],
                seq=seq,
                event_type="record_upsert",
                payload={"kind": data.get("kind", ""), "status": data.get("status", "")},
            )
        elif op.kind == "part":
            part_data = {key: value for key, value in data.items() if key != "turn_id"}
            store.upsert_part(**part_data)
        elif op.kind == "event":
            store.append_event(**data)
        elif op.kind == "meta":
            store.set_meta(data["thread_id"], data["key"], data["value"])
        elif op.kind == "incomplete":
            store.mark_incomplete(data["thread_id"], data["turn_id"])
        elif op.kind == "delete_thread":
            store.delete_thread(data["thread_id"])
        else:
            raise ValueError(f"未知 trace 操作：{op.kind}")

    def _drain_dropped_marks(self) -> None:
        with self._lock:
            dropped = self._dropped_turns
            if not dropped:
                return
            self._dropped_turns = set()
        for principal, thread_id, turn_id in dropped:
            try:
                self.pool.store_for(principal).mark_incomplete(thread_id, turn_id)
            except Exception:  # noqa: BLE001 - 不完整标记失败不阻塞后续写入
                log.warning(
                    "trace 不完整标记写入失败 thread=%s turn=%s",
                    thread_id,
                    turn_id,
                    exc_info=True,
                )

    def _record_drop(self, op: TraceOp) -> None:
        with self._lock:
            self._dropped += 1
            thread_id = op.data.get("thread_id")
            turn_id = op.data.get("turn_id")
            if thread_id and turn_id:
                self._dropped_turns.add(
                    (op.principal, str(thread_id), str(turn_id))
                )

    # ------------------------------------------------------------------ 提交
    def submit(self, op: TraceOp, *, required: bool = False) -> bool:
        """非阻塞提交；队列满返回 ``False`` 并标记该轮 incomplete。

        ``required=True`` 用于 turn 生命周期与删除操作：这些操作缺失会让
        turn 永远停在 running 或让已删会话的 trace 残留，因此队列满时短暂
        等待空位而不是直接丢弃。
        """
        self._ensure_thread()
        if required:
            with self._lock:
                stopped = self._stopped
            if not stopped:
                try:
                    self._queue.put(op, timeout=5.0)
                    return True
                except queue.Full:
                    pass
        else:
            try:
                self._queue.put_nowait(op)
                return True
            except queue.Full:
                pass
        self._record_drop(op)
        return False

    def flush(self, timeout: float = 5.0) -> bool:
        """等待已提交操作落库；仅测试与优雅关闭使用。"""
        self._ensure_thread()
        event = threading.Event()
        try:
            self._queue.put(TraceOp("flush", "", event=event), timeout=timeout)
        except queue.Full:
            return False
        return event.wait(timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            thread = self._thread
            if thread is None:
                self._stopped = True
                return
        self.flush(timeout)
        with self._lock:
            self._stopped = True
            thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            return
        thread.join(timeout)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "queued": self._queue.qsize(),
                "dropped": self._dropped,
                "written": self._written,
                "errors": self._errors,
            }
