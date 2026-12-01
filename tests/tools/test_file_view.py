"""file_view 业务逻辑测试（纯函数，不启动 Agent）。"""

from __future__ import annotations

from pathlib import Path

from fiagent.tools.file_view import format_view_result, read_target


def _read(
    path: str,
    root: Path,
    *,
    max_lines: int = 120,
    max_line_chars: int = 2000,
    max_bytes: int = 1_000_000,
    binary_sniff_bytes: int = 8192,
    offset: int = 0,
    limit: int | None = None,
):
    return read_target(
        path,
        root=root,
        max_lines=max_lines,
        max_line_chars=max_line_chars,
        max_bytes=max_bytes,
        binary_sniff_bytes=binary_sniff_bytes,
        offset=offset,
        limit=limit,
    )


def test_reads_file_content(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("l1\nl2\nl3\n", encoding="utf-8")
    result = _read("a.txt", tmp_path)
    assert result.kind == "file"
    assert result.content == "l1\nl2\nl3"
    assert result.total_lines == 3
    assert result.returned_lines == 3
    assert result.truncated is False


def test_truncates_by_max_lines(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("\n".join(f"line{i}" for i in range(10)), encoding="utf-8")
    result = _read("a.txt", tmp_path, max_lines=3)
    assert result.returned_lines == 3
    assert result.remaining_lines == 7
    assert result.truncated is True
    assert "后 7 行未显示" in format_view_result(result)


def test_offset_pages_through_file(tmp_path: Path) -> None:
    """offset 从中间开始读，并给出下一次继续用的 offset。"""
    (tmp_path / "a.txt").write_text("\n".join(f"line{i}" for i in range(10)), encoding="utf-8")
    result = _read("a.txt", tmp_path, max_lines=3, offset=3)

    assert result.content == "line3\nline4\nline5"
    assert result.offset == 3
    assert result.returned_lines == 3
    assert result.skipped_lines == 3
    assert result.remaining_lines == 4

    text = format_view_result(result)
    assert "显示第 4–6 行，共 10 行" in text
    assert "前 3 行未显示" in text
    assert "继续查看请用 offset=6" in text


def test_offset_past_end_reports_total(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("l1\nl2\nl3", encoding="utf-8")
    result = _read("a.txt", tmp_path, offset=5)

    assert result.content == ""
    assert result.returned_lines == 0
    assert result.has_more is False
    assert "已超出末尾：共 3 行" in format_view_result(result)


def test_offset_only_note_when_window_reaches_end(tmp_path: Path) -> None:
    """offset > 0 但已读到末尾：只提示前面的行，不给继续用的 offset。"""
    (tmp_path / "a.txt").write_text("l1\nl2\nl3", encoding="utf-8")
    text = format_view_result(_read("a.txt", tmp_path, offset=1))

    assert "显示第 2–3 行，共 3 行" in text
    assert "前 1 行未显示" in text
    assert "继续查看" not in text


def test_limit_cannot_exceed_max_lines(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("\n".join(f"l{i}" for i in range(20)), encoding="utf-8")
    result = _read("a.txt", tmp_path, max_lines=5, limit=100)

    assert result.returned_lines == 5


def test_limit_smaller_than_max_lines(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("\n".join(f"l{i}" for i in range(20)), encoding="utf-8")
    result = _read("a.txt", tmp_path, max_lines=5, limit=2)

    assert result.content == "l0\nl1"
    assert result.returned_lines == 2


def test_invalid_offset_and_limit(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")

    offset_result = _read("a.txt", tmp_path, offset=-1)
    assert offset_result.kind == "invalid"
    assert "offset 必须 >= 0" in offset_result.content

    limit_result = _read("a.txt", tmp_path, limit=0)
    assert limit_result.kind == "invalid"
    assert "limit 必须 > 0" in limit_result.content


def test_directory_supports_offset(tmp_path: Path) -> None:
    for index in range(4):
        (tmp_path / f"f{index}.txt").write_text("x", encoding="utf-8")
    result = _read(".", tmp_path, max_lines=2, offset=2)

    assert result.total_lines == 4
    assert result.skipped_lines == 2
    assert "f2.txt" in result.content
    assert "f0.txt" not in result.content


def test_truncates_long_lines(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x" * 50, encoding="utf-8")
    result = _read("a.txt", tmp_path, max_line_chars=10)
    assert result.content == "x" * 10


def test_missing_path(tmp_path: Path) -> None:
    result = _read("nope.txt", tmp_path)
    assert result.kind == "missing"
    assert "路径不存在" in result.content


def test_lists_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    result = _read(".", tmp_path)
    assert result.kind == "directory"
    assert "sub/" in result.content
    assert "a.txt" in result.content


def test_directory_listing_is_truncated(tmp_path: Path) -> None:
    for index in range(5):
        (tmp_path / f"f{index}.txt").write_text("x", encoding="utf-8")
    result = _read(".", tmp_path, max_lines=2)
    assert result.returned_lines == 2
    assert result.truncated is True


def test_binary_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"\x00\x01\x02")
    result = _read("a.bin", tmp_path)
    assert result.kind == "binary"
    assert "二进制文件" in result.content


def test_oversized_file_is_not_read(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")
    result = _read("big.txt", tmp_path, max_bytes=10)
    assert result.truncated is True
    assert "文件过大" in result.content


def test_absolute_path_is_allowed(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("hello", encoding="utf-8")
    result = _read(str(target), tmp_path)
    assert result.content == "hello"
