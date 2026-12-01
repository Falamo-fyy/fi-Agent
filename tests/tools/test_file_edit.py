"""file_edit 业务逻辑测试（纯函数 + 工具包装）。"""

from __future__ import annotations

from pathlib import Path

from fiagent.config import Settings
from fiagent.tools.file_edit import apply_edit, format_edit_result, replace_in_text
from tests.support import make_tool_runtime


def _apply(tmp_path: Path, old: str, new: str, *, write: bool = True, **kwargs):
    return apply_edit(
        "a.py",
        old,
        new,
        root=tmp_path,
        write=write,
        max_bytes=kwargs.pop("max_bytes", 1_000_000),
        max_diff_lines=kwargs.pop("max_diff_lines", 60),
        **kwargs,
    )


def _make_file(tmp_path: Path, content: str = "VALUE = 1\nOTHER = 2\n") -> Path:
    target = tmp_path / "a.py"
    target.write_text(content, encoding="utf-8")
    return target


# ------------------------------------------------------------------ 纯逻辑


def test_replaces_unique_occurrence(tmp_path: Path) -> None:
    _make_file(tmp_path)
    result = _apply(tmp_path, "VALUE = 1", "VALUE = 3")
    assert result.ok
    assert result.occurrences == 1
    assert "-VALUE = 1" in result.diff
    assert "+VALUE = 3" in result.diff


def test_preview_does_not_write(tmp_path: Path) -> None:
    target = _make_file(tmp_path)
    result = _apply(tmp_path, "VALUE = 1", "VALUE = 3", write=False)
    assert result.ok
    assert result.written is False
    assert target.read_text(encoding="utf-8") == "VALUE = 1\nOTHER = 2\n"


def test_confirmed_write_changes_file(tmp_path: Path) -> None:
    target = _make_file(tmp_path)
    result = _apply(tmp_path, "VALUE = 1", "VALUE = 3")
    assert result.written is True
    assert target.read_text(encoding="utf-8") == "VALUE = 3\nOTHER = 2\n"


def test_old_string_not_found(tmp_path: Path) -> None:
    _make_file(tmp_path)
    result = _apply(tmp_path, "MISSING = 0", "x")
    assert result.status == "not_found"
    assert "未找到 old_string" in result.message
    assert result.diff == ""


def test_ambiguous_old_string(tmp_path: Path) -> None:
    _make_file(tmp_path, "x = 1\nx = 1\n")
    result = _apply(tmp_path, "x = 1", "x = 2")
    assert result.status == "not_unique"
    assert result.occurrences == 2
    assert "出现 2 处" in result.message


def test_replace_all(tmp_path: Path) -> None:
    target = _make_file(tmp_path, "x = 1\nx = 1\n")
    result = _apply(tmp_path, "x = 1", "x = 2", replace_all=True)
    assert result.ok
    assert result.occurrences == 2
    assert target.read_text(encoding="utf-8") == "x = 2\nx = 2\n"


def test_empty_old_string_is_rejected(tmp_path: Path) -> None:
    _make_file(tmp_path)
    result = _apply(tmp_path, "", "x")
    assert result.status == "error"
    assert "不能为空" in result.message


def test_identical_strings_are_rejected(tmp_path: Path) -> None:
    _make_file(tmp_path)
    result = _apply(tmp_path, "VALUE = 1", "VALUE = 1")
    assert result.status == "error"


def test_missing_file(tmp_path: Path) -> None:
    result = _apply(tmp_path, "a", "b")
    assert result.status == "not_found"
    assert "文件不存在" in result.message


def test_directory_target_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.py").mkdir()
    result = _apply(tmp_path, "a", "b")
    assert result.status == "error"
    assert "目录" in result.message


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    _make_file(tmp_path, "x" * 100)
    result = _apply(tmp_path, "x", "y", max_bytes=10)
    assert result.status == "error"
    assert "过大" in result.message


def test_crlf_file_can_be_edited(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_bytes(b"VALUE = 1\r\nOTHER = 2\r\n")
    result = _apply(tmp_path, "VALUE = 1", "VALUE = 3")
    assert result.ok
    assert target.read_bytes() == b"VALUE = 3\r\nOTHER = 2\r\n"


def test_diff_is_truncated(tmp_path: Path) -> None:
    _make_file(tmp_path, "".join(f"line{i}\n" for i in range(50)))
    result = _apply(tmp_path, "line0", "X", max_diff_lines=5)
    assert "diff 已截断" in result.diff


def test_replace_in_text_is_pure() -> None:
    result = replace_in_text("abc", "b", "B")
    assert result.ok
    assert result.status == "ok"


def test_format_preview_mentions_confirm() -> None:
    result = replace_in_text("abc", "b", "B", path="x.py")
    text = format_edit_result(result)
    assert "预览（未写入）" in text
    assert "confirm=true" in text


def test_format_error_is_explicit() -> None:
    result = replace_in_text("abc", "zzz", "B", path="x.py")
    text = format_edit_result(result)
    assert "未修改" in text
    assert "未找到 old_string" in text


# ------------------------------------------------------------------ 工具包装


def test_tool_wrapper_previews_then_writes(tmp_path: Path) -> None:
    target = _make_file(tmp_path)
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    runtime = make_tool_runtime(settings)

    preview = file_edit_call(runtime, {"path": "a.py", "old_string": "VALUE = 1", "new_string": "VALUE = 3"})
    assert "预览（未写入）" in preview
    assert target.read_text(encoding="utf-8") == "VALUE = 1\nOTHER = 2\n"

    applied = file_edit_call(
        runtime,
        {"path": "a.py", "old_string": "VALUE = 1", "new_string": "VALUE = 3", "confirm": True},
    )
    assert "已写入" in applied
    assert target.read_text(encoding="utf-8") == "VALUE = 3\nOTHER = 2\n"


def file_edit_call(runtime, args: dict) -> str:
    """直接调用工具包装（绕过模型，显式注入 runtime）。"""
    from fiagent.tools.file_edit import file_edit

    return file_edit.invoke({**args, "runtime": runtime})
