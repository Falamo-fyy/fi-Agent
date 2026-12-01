"""后台命令通知缓冲（server.notices）的单测：顺序、隔离、上限、读后确认。"""

from __future__ import annotations

import threading

from server.notices import (
    MAX_COMMAND_CHARS,
    MAX_NOTICES_PER_THREAD,
    ThreadNotices,
    format_process_stopped,
)


def test_push_then_discard_returns_all_in_order() -> None:
    notices = ThreadNotices()
    notices.push("t1", "第一条")
    notices.push("t1", "第二条")

    assert notices.peek("t1") == ["第一条", "第二条"]
    notices.discard("t1")
    assert notices.peek("t1") == [], "确认丢弃后不能重复注入"


def test_peek_does_not_consume() -> None:
    """写入失败或时机不安全时，通知必须留在缓冲里等下一次。"""
    notices = ThreadNotices()
    notices.push("t1", "通知")

    assert notices.peek("t1") == ["通知"]
    assert notices.peek("t1") == ["通知"]
    notices.discard("t1", 1)
    assert notices.peek("t1") == []


def test_discard_partial_keeps_newer_notices() -> None:
    """按写入条数确认：写入期间新 push 的通知不能被连带丢弃。"""
    notices = ThreadNotices()
    notices.push("t1", "旧的")
    pending = notices.peek("t1")
    notices.push("t1", "新的")

    notices.discard("t1", len(pending))
    assert notices.peek("t1") == ["新的"]


def test_threads_are_isolated() -> None:
    notices = ThreadNotices()
    notices.push("t1", "甲会话的通知")

    assert notices.peek("t2") == []
    assert notices.peek("t1") == ["甲会话的通知"]


def test_cap_drops_oldest() -> None:
    notices = ThreadNotices()
    for index in range(MAX_NOTICES_PER_THREAD + 5):
        notices.push("t1", f"通知{index}")

    kept = notices.peek("t1")
    assert len(kept) == MAX_NOTICES_PER_THREAD
    assert kept[0] == "通知5", "超出上限时丢弃的必须是最旧的通知"
    assert kept[-1] == f"通知{MAX_NOTICES_PER_THREAD + 4}"


def test_push_is_thread_safe() -> None:
    notices = ThreadNotices()
    threads = [
        threading.Thread(target=notices.push, args=("t1", f"通知{index}"))
        for index in range(16)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(notices.peek("t1")) == 16


# ---------------------------------------------------------------- 通知文案


def test_format_collapses_newlines_and_keeps_pid() -> None:
    text = format_process_stopped("npm run dev\n--port 3000", 4321)

    assert "\n" not in text
    assert "npm run dev --port 3000" in text
    assert "4321" in text


def test_format_truncates_long_command() -> None:
    """命令由模型生成、长度不受限，通知会长期留在 checkpoint 里。"""
    text = format_process_stopped("x" * (MAX_COMMAND_CHARS * 3), 1)

    assert "…" in text
    assert len(text) < MAX_COMMAND_CHARS + 100
