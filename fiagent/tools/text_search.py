"""text_search 工具：在文件树中按内容或文件名检索。

分层约定（可复用性）：见 ``file_view.py`` 的说明——纯业务逻辑与 ``@tool`` 包装分离，
纯逻辑不依赖 LangChain，可脱离模型单测与复用。
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain.tools import ToolRuntime, tool

from ..paths import resolve_path
from ..orchestration.runtime import settings_from_runtime, workspace_root_from_runtime

SearchMode = Literal["content", "filename"]

_GLOB_CHARS = ("*", "?", "[")


@dataclass(slots=True)
class SearchHit:
    """一条命中记录。"""

    path: str
    # filename 模式下为 0
    line_number: int
    line: str


@dataclass(slots=True)
class SearchResult:
    """一次检索的纯结果。"""

    query: str
    mode: SearchMode = "content"
    hits: list[SearchHit] = field(default_factory=list)
    files_scanned: int = 0
    truncated: bool = False
    message: str = ""

    @property
    def hit_count(self) -> int:
        return len(self.hits)


def _is_ignored(name: str, *, ignore_dirs: tuple[str, ...], ignore_globs: tuple[str, ...]) -> bool:
    """目录名 / 文件名是否命中忽略规则。"""
    lowered = name.lower()
    return any(lowered == d.lower() for d in ignore_dirs) or any(
        fnmatch.fnmatch(lowered, g.lower()) for g in ignore_globs
    )


def _filename_matches(name: str, query: str) -> bool:
    """文件名匹配：带通配符按 glob，否则按子串（均不区分大小写）。"""
    if any(char in query for char in _GLOB_CHARS):
        return fnmatch.fnmatch(name.lower(), query.lower())
    return query.lower() in name.lower()


def search_tree(
    query: str,
    *,
    root: Path,
    search_root: str = ".",
    mode: SearchMode = "content",
    max_depth: int = 10,
    max_results: int = 200,
    max_matches_per_file: int = 50,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: tuple[str, ...] = (),
    ignore_globs: tuple[str, ...] = (),
    max_line_chars: int,
) -> SearchResult:
    """纯业务逻辑：按内容或文件名检索文件树。

    Args:
        query: 内容关键字或文件名通配符。
        root: 工作目录根。
        search_root: 相对 ``root`` 的检索起点。
        mode: ``content`` 检索正文，``filename`` 检索文件名。
        max_depth: 递归深度上限（相对检索起点）。
        max_results: 命中总条数上限。
        max_matches_per_file: 单文件命中条数上限。
        max_file_bytes: 参与检索的最大文件字节数。
        ignore_dirs: 忽略的目录名。
        ignore_globs: 忽略的文件通配符。
        max_line_chars: 命中行的展示长度。

    Returns:
        :class:`SearchResult`，与 LangChain 无关。
    """
    if not query.strip():
        return SearchResult(query=query, mode=mode, message="查询关键字不能为空。")

    start = resolve_path(search_root, root)
    if not start.exists():
        return SearchResult(query=query, mode=mode, message=f"检索起点不存在：{start}")

    result = SearchResult(query=query, mode=mode)
    needle = query.lower()

    for dirpath, dirnames, filenames in os.walk(start, topdown=True):
        relative = Path(dirpath).relative_to(start)
        depth = len(relative.parts)
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ignored(d, ignore_dirs=ignore_dirs, ignore_globs=ignore_globs)
        )
        if depth >= max_depth:
            dirnames[:] = []

        for filename in sorted(filenames):
            if _is_ignored(filename, ignore_dirs=ignore_dirs, ignore_globs=ignore_globs):
                continue
            file_path = Path(dirpath) / filename
            relative_path = (relative / filename).as_posix() if str(relative) != "." else filename

            if mode == "filename":
                result.files_scanned += 1
                if _filename_matches(filename, query):
                    result.hits.append(SearchHit(path=relative_path, line_number=0, line=filename))
                    result.truncated = result.truncated or len(result.hits) >= max_results
                if len(result.hits) >= max_results:
                    return result
                continue

            result.files_scanned += 1
            if file_path.stat().st_size > max_file_bytes:
                continue
            try:
                text = file_path.read_bytes().decode("utf-8", errors="replace")
            except OSError:
                continue
            if "\x00" in text[:4096]:
                continue

            per_file = 0
            for line_number, line in enumerate(text.splitlines(), start=1):
                if needle not in line.lower():
                    continue
                result.hits.append(SearchHit(path=relative_path, line_number=line_number, line=line[:max_line_chars]))
                per_file += 1
                if per_file >= max_matches_per_file:
                    result.truncated = True
                    break
                if len(result.hits) >= max_results:
                    result.truncated = True
                    return result

    return result


def format_search_result(result: SearchResult) -> str:
    """把纯结果格式化成给模型看的文本（纯函数）。"""
    if result.message:
        return f"[text_search] {result.message}"
    if not result.hits:
        return f"[text_search] 未找到匹配 {result.query!r} 的内容（已扫描 {result.files_scanned} 个文件）。"

    lines = [f"[text_search] 命中 {result.hit_count} 处（已扫描 {result.files_scanned} 个文件）："]
    lines.extend(f"{hit.path}:{hit.line_number}: {hit.line}" for hit in result.hits)
    if result.truncated:
        lines.append("（命中过多，结果已截断；请用更精确的关键字或缩小 path 范围。）")
    return "\n".join(lines)


@tool(parse_docstring=True)
def text_search(
    query: str,
    path: str = ".",
    mode: SearchMode = "content",
    *,
    runtime: ToolRuntime,
) -> str:
    """在文件树中按内容关键字或文件名检索。

    需要"找出包含某关键字的文件"或"找出某类文件在哪"时使用本工具；
    不要用 shell 的 grep/rg/find 绕道。

    Args:
        query: 内容关键字（mode=content）或文件名通配符（mode=filename）。
        path: 检索起点，相对工作目录，默认为整个工作目录。
        mode: ``content`` 检索正文；``filename`` 检索文件名。
    """
    settings = settings_from_runtime(runtime)
    result = search_tree(
        query,
        root=workspace_root_from_runtime(runtime),
        search_root=path,
        mode=mode,
        max_depth=settings.tool_search_max_depth,
        max_results=settings.tool_search_max_results,
        max_matches_per_file=settings.tool_search_max_matches_per_file,
        max_file_bytes=settings.tool_search_max_file_bytes,
        ignore_dirs=tuple(settings.tool_search_ignore_dirs),
        ignore_globs=tuple(settings.tool_search_ignore_globs),
        max_line_chars=settings.tool_search_max_line_chars,
    )
    return format_search_result(result)
