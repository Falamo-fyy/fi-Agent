"""text_search 业务逻辑测试（纯函数，不启动 Agent）。"""

from __future__ import annotations

from pathlib import Path

from fiagent.tools.text_search import format_search_result, search_tree


def _search(query: str, root: Path, **kwargs):
    params = {
        "root": root,
        "max_depth": 10,
        "max_results": 200,
        "max_matches_per_file": 50,
        "max_file_bytes": 2_000_000,
        "ignore_dirs": (".git", "node_modules"),
        "ignore_globs": ("*.pyc",),
        "max_line_chars": 200,
    }
    params.update(kwargs)
    return search_tree(query, **params)


def test_finds_content(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def f():\n    # TODO: fix\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("nothing here\n", encoding="utf-8")
    result = _search("TODO", tmp_path)
    assert result.hit_count == 1
    assert result.hits[0].path == "a.py"
    assert result.hits[0].line_number == 2
    assert "TODO" in result.hits[0].line
    assert result.files_scanned == 2


def test_search_is_case_insensitive(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("todo item\n", encoding="utf-8")
    result = _search("todo", tmp_path)
    assert result.hit_count == 1


def test_finds_filename(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text("y = 2\n", encoding="utf-8")
    result = _search("service", tmp_path, mode="filename")
    assert result.hit_count == 1
    assert result.hits[0].path == "service.py"


def test_filename_glob(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("y = 2\n", encoding="utf-8")
    result = _search("*.py", tmp_path, mode="filename")
    assert [hit.path for hit in result.hits] == ["a.py"]


def test_ignores_directories(tmp_path: Path) -> None:
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.py").write_text("TODO\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("TODO\n", encoding="utf-8")
    result = _search("TODO", tmp_path)
    assert [hit.path for hit in result.hits] == ["app.py"]


def test_respects_max_results(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("TODO\nTODO\nTODO\n", encoding="utf-8")
    result = _search("TODO", tmp_path, max_results=2)
    assert result.hit_count == 2
    assert result.truncated is True


def test_respects_max_matches_per_file(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("TODO\n" * 10, encoding="utf-8")
    result = _search("TODO", tmp_path, max_matches_per_file=3)
    assert result.hit_count == 3
    assert result.truncated is True


def test_missing_start_path(tmp_path: Path) -> None:
    result = _search("TODO", tmp_path, search_root="nope")
    assert result.hits == []
    assert "检索起点不存在" in result.message


def test_empty_query_is_rejected(tmp_path: Path) -> None:
    result = _search("  ", tmp_path)
    assert "不能为空" in result.message


def test_no_match_message(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    result = _search("missing", tmp_path)
    assert result.hit_count == 0
    assert "未找到匹配" in format_search_result(result)


def test_hit_line_is_truncated(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("TODO " + "x" * 500, encoding="utf-8")
    result = _search("TODO", tmp_path, max_line_chars=20)
    assert len(result.hits[0].line) == 20
