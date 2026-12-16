"""每轮模型与输出速度：SSE 出口补齐模型标识并落会话库，历史恢复时回填。

``done`` 事件里的模型名优先取厂商回填的 ``model_name``；审批 / 提问恢复的那一轮
不经过 ``/api/chat`` 的模型解析，可能为空——此时回退到会话记住的模型标识，
保证页面上这一行永远有可读内容。

统计落库失败只记日志：它是展示层的附加信息，不能因为写盘失败把已经生成好的
回答变成一条错误事件。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from server import sessions

log = logging.getLogger(__name__)


def annotate(
    events: Iterator[dict[str, Any]], *, path: Path, thread_id: str
) -> Iterator[dict[str, Any]]:
    """给 ``done`` 的 ``stats`` 补模型标识并写入会话库。"""
    for event in events:
        if event.get("type") == "done":
            enriched = _enrich(event, path, thread_id)
            if enriched is not None:
                event = enriched
        yield event


def stats_by_message(path: Path, thread_id: str) -> dict[str, dict[str, Any]]:
    """历史恢复用：该会话每轮统计，按消息 id 索引（读取失败按无数据处理）。"""
    try:
        return sessions.turn_stats_by_message(path, thread_id)
    except Exception as exc:  # noqa: BLE001 - 历史里的附加信息缺失不该让整页打不开
        log.warning("读取本轮输出统计失败 thread=%s：%s", thread_id, exc)
        return {}


def _enrich(
    event: dict[str, Any], path: Path, thread_id: str
) -> dict[str, Any] | None:
    """返回补齐后的 ``done`` 事件；没有统计载荷时返回 ``None``（原样透传）。"""
    stats = event.get("stats")
    if not isinstance(stats, dict):
        return None
    if not stats.get("model"):
        stats = {**stats, "model": _session_model_id(path, thread_id)}
    _save(path, thread_id, stats)
    return {**event, "stats": stats}


def _save(path: Path, thread_id: str, stats: dict[str, Any]) -> None:
    try:
        sessions.save_turn_stats(path, thread_id, stats)
    except Exception as exc:  # noqa: BLE001 - 展示层附加信息，写失败不影响本轮结果
        log.warning("本轮输出统计写入失败 thread=%s：%s", thread_id, exc)


def _session_model_id(path: Path, thread_id: str) -> str:
    try:
        entry = sessions.get_session_model(path, thread_id) or {}
    except Exception:  # noqa: BLE001 - 读不到就留空，前端只显示速度
        return ""
    return str(entry.get("model_id") or "")
