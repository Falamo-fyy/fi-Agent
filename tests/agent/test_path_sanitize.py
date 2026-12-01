"""路径归一化 / 脱敏测试：纯函数，不启动 Agent、不访问网络。"""

from __future__ import annotations

import logging
from pathlib import Path

from fiagent.guardrails.path_sanitize import (
    REDACTED_PLACEHOLDER,
    SanitizeMode,
    StreamPathSanitizer,
    sanitize_args,
    sanitize_content,
    sanitize_paths,
)

ROOT_WIN = Path(r"D:\agent\data\workspaces\u7")
ROOT_POSIX = "/home/app/workspaces/u7"


# --------------------------------------------------------------------------- relative
def test_relative_replaces_workspace_root_with_dot() -> None:
    text = "工作目录 D:\\agent\\data\\workspaces\\u7 是空的"
    assert sanitize_paths(text, ROOT_WIN) == "工作目录 . 是空的"


def test_relative_strips_root_prefix_from_file_path() -> None:
    text = "读取 D:\\agent\\data\\workspaces\\u7\\src\\app.py 失败"
    assert sanitize_paths(text, ROOT_WIN) == "读取 src\\app.py 失败"


def test_relative_is_case_insensitive_on_windows() -> None:
    text = "d:\\AGENT\\Data\\workspaces\\U7\\a.txt"
    assert sanitize_paths(text, ROOT_WIN) == "a.txt"


def test_relative_accepts_forward_slashes() -> None:
    assert sanitize_paths("D:/agent/data/workspaces/u7/a.txt", ROOT_WIN) == "a.txt"


def test_relative_accepts_repr_escaped_backslashes() -> None:
    # 异常消息里路径常以 repr 形态出现：分隔符被写成双反斜杠
    text = "FileNotFoundError: 'D:\\\\agent\\\\data\\\\workspaces\\\\u7\\\\a.txt'"
    assert sanitize_paths(text, ROOT_WIN) == "FileNotFoundError: 'a.txt'"


def test_relative_handles_long_path_prefix() -> None:
    text = "\\\\?\\D:\\agent\\data\\workspaces\\u7\\a.txt"
    assert sanitize_paths(text, ROOT_WIN) == "a.txt"


def test_relative_handles_posix_root() -> None:
    assert sanitize_paths("/home/app/workspaces/u7/a.txt", ROOT_POSIX) == "a.txt"
    assert sanitize_paths("工作目录 /home/app/workspaces/u7 是空的", ROOT_POSIX) == "工作目录 . 是空的"


def test_relative_keeps_out_of_workspace_paths() -> None:
    # traceback 里的系统路径是排错线索，默认不改写
    text = 'File "/usr/lib/python3.12/json/decoder.py", line 353'
    assert sanitize_paths(text, ROOT_POSIX) == text


def test_relative_drops_root_prefix_when_match_ends_at_separator() -> None:
    # 中文目录名不在路径字符集里，匹配会在分隔符处截断：不能留下 ".新项目" 这种粘连
    text = "D:\\agent\\data\\workspaces\\u7\\新项目\\a.txt"
    assert sanitize_paths(text, ROOT_WIN) == "新项目\\a.txt"


# --------------------------------------------------------------------------- redact
def test_redact_masks_out_of_workspace_paths() -> None:
    text = 'File "/usr/lib/python3.12/json/decoder.py", line 353'
    expected = f'File "{REDACTED_PLACEHOLDER}", line 353'
    assert sanitize_paths(text, ROOT_POSIX, SanitizeMode.REDACT) == expected


def test_redact_still_relativizes_workspace_paths() -> None:
    text = "D:\\agent\\data\\workspaces\\u7\\a.txt 与 C:\\Windows\\System32\\cmd.exe"
    expected = f"a.txt 与 {REDACTED_PLACEHOLDER}"
    assert sanitize_paths(text, ROOT_WIN, SanitizeMode.REDACT) == expected


# --------------------------------------------------------------------------- audit
def test_audit_does_not_rewrite_but_logs(caplog) -> None:
    text = "工作目录 D:\\agent\\data\\workspaces\\u7"
    with caplog.at_level(logging.WARNING, logger="fiagent.guardrails.path_sanitize"):
        result = sanitize_paths(text, ROOT_WIN, SanitizeMode.AUDIT, layer="unit")
    assert result == text
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "fiagent.guardrails.path_sanitize"
    ]
    assert any("路径归一化" in message and "mode=audit" in message for message in messages)


def test_unknown_mode_falls_back_to_relative() -> None:
    assert SanitizeMode.parse("没这个模式") is SanitizeMode.RELATIVE
    assert SanitizeMode.parse("REDACT") is SanitizeMode.REDACT


# --------------------------------------------------------------------------- 边界
def test_no_path_is_untouched() -> None:
    text = "这是一句普通的话，比例 3/4，时间 12:30:45，链接 https://example.com/home/x"
    assert sanitize_paths(text, ROOT_WIN) == text


def test_empty_and_none_root_are_safe() -> None:
    assert sanitize_paths("", ROOT_WIN) == ""
    # 没有工作区根时无法相对化；relative 模式保持原样
    assert sanitize_paths("D:\\a\\b.txt", None) == "D:\\a\\b.txt"


# --------------------------------------------------------------------------- 内容块 / 参数
def test_content_blocks_are_sanitized() -> None:
    blocks = [
        {"type": "text", "text": "D:\\agent\\data\\workspaces\\u7\\a.txt"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]
    assert sanitize_content(blocks, ROOT_WIN) == [
        {"type": "text", "text": "a.txt"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]


def test_args_are_sanitized_recursively() -> None:
    args = {
        "path": "D:\\agent\\data\\workspaces\\u7\\a.txt",
        "options": ["/home/app/workspaces/u7/b.txt", 3],
        "nested": {"cwd": "D:\\agent\\data\\workspaces\\u7"},
    }
    assert sanitize_args(args, ROOT_WIN) == {
        "path": "a.txt",
        "options": ["/home/app/workspaces/u7/b.txt", 3],
        "nested": {"cwd": "."},
    }


# --------------------------------------------------------------------------- 流式
def test_stream_holds_split_path_until_complete() -> None:
    sanitizer = StreamPathSanitizer(ROOT_WIN)
    # 盘符先到：此时必须扣住，否则 "D:" 已被下发、后半个路径无法再识别
    assert sanitizer.feed("工作目录 D:") == "工作目录 "
    # 路径到缓冲末尾时仍可能没写完，继续扣住
    assert sanitizer.feed("\\agent\\data\\workspaces\\u7\\a.txt") == ""
    # 出现终止符（空格）后才确定路径完整，清洗并放行
    assert sanitizer.feed(" 是空的") == "a.txt 是空的"
    assert sanitizer.flush() == ""


def test_stream_releases_normal_text_immediately() -> None:
    sanitizer = StreamPathSanitizer(ROOT_WIN)
    assert sanitizer.feed("这是一句普通的话，") == "这是一句普通的话，"
    assert sanitizer.feed("和/或") == "和/或"
    assert sanitizer.flush() == ""


def test_stream_flushes_pending_tail() -> None:
    sanitizer = StreamPathSanitizer(ROOT_WIN)
    # 路径一直写到流结束都没有终止符：扣住的尾巴在 flush 时清洗交出
    assert sanitizer.feed("D:\\agent\\data\\workspaces\\u7\\a.txt") == ""
    assert sanitizer.flush() == "a.txt"


def test_stream_forces_release_over_hold_limit() -> None:
    sanitizer = StreamPathSanitizer(ROOT_WIN, hold_limit=16)
    fed = sanitizer.feed("D:\\agent\\data\\workspaces\\u7\\a" * 3)
    assert fed  # 超过上限必须放行，不能把长文本永久扣住
