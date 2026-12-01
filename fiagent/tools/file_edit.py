"""file_edit 工具：对文件做精确的局部写入或替换。

分层约定（可复用性）：见 ``file_view.py`` 的说明——纯业务逻辑与 ``@tool`` 包装分离。
本工具只做"定位替换"，不做整文件重写，避免误伤文件其它部分。

写入采用**两阶段**流程：第一次调用只返回 diff 预览（不落盘），模型确认后再带
``confirm=True`` 调用一次才真正写入——这是"编辑前返回 diff 摘要，由模型决定是否继续"。
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from ..paths import resolve_path
from ..orchestration.runtime import settings_from_runtime, workspace_root_from_runtime


@dataclass(slots=True)
class EditResult:
    """一次文件编辑的纯结果。"""

    path: str
    # "ok" | "not_found" | "not_unique" | "error"
    status: str
    occurrences: int = 0
    diff: str = ""
    message: str = ""
    written: bool = False

    @property
    def ok(self) -> bool:
        """定位替换是否成功（不代表已写盘）。"""
        return self.status == "ok"


def _match_variants(text: str, old_string: str) -> tuple[str, int]:
    """在文本中定位 old_string，兼容 CRLF / LF 换行差异。

    Returns:
        ``(实际命中的片段, 命中次数)``；未命中时返回 ``(old_string, 0)``。
    """
    count = text.count(old_string)
    if count:
        return old_string, count
    alt = old_string.replace("\r\n", "\n").replace("\n", "\r\n")
    if alt != old_string:
        alt_count = text.count(alt)
        if alt_count:
            return alt, alt_count
    return old_string, 0


def replace_in_text(
    text: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
    path: str = "<text>",
) -> EditResult:
    """纯业务逻辑：在文本中做一次精确替换。

    Args:
        text: 目标文本内容。
        old_string: 待替换的原文，必须非空且能唯一定位（除非 ``replace_all``）。
        new_string: 新文本。
        replace_all: 是否替换全部出现。
        path: 结果里回显用的路径标识。

    Returns:
        :class:`EditResult`；当 ``old_string`` 不存在或不唯一时状态分别为
        ``not_found`` / ``not_unique``，此时不会产生任何修改。
    """
    if not old_string:
        return EditResult(path=path, status="error", message="old_string 不能为空。")
    if old_string == new_string:
        return EditResult(path=path, status="error", message="old_string 与 new_string 相同，无需修改。")

    matched, count = _match_variants(text, old_string)
    if count == 0:
        return EditResult(
            path=path,
            status="not_found",
            message=(
                f"未找到 old_string（{old_string!r}）；"
                "请先用 file_view 确认原文，并确保 old_string 与文件内容逐字一致。"
            ),
        )
    if count > 1 and not replace_all:
        return EditResult(
            path=path,
            status="not_unique",
            occurrences=count,
            message=(
                f"old_string 在文件中出现 {count} 处，无法唯一定位；"
                "请提供更长且唯一的上下文片段，或设置 replace_all=true。"
            ),
        )

    updated = text.replace(matched, new_string) if replace_all else text.replace(matched, new_string, 1)
    return EditResult(path=path, status="ok", occurrences=count, diff=build_diff(path, text, updated))


def build_diff(path: str, before: str, after: str, *, max_lines: int = 60) -> str:
    """生成统一 diff（纯函数，超出行数上限时截断）。"""
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=path,
            tofile=path,
            lineterm="",
        )
    )
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + [f"...（diff 已截断，共 {len(diff_lines)} 行）"]
    return "\n".join(diff_lines)


def apply_edit(
    path: str,
    old_string: str,
    new_string: str,
    *,
    root: Path,
    replace_all: bool = False,
    max_bytes: int = 1_000_000,
    max_diff_lines: int = 60,
    write: bool = True,
) -> EditResult:
    """纯业务逻辑：读写文件并应用一次替换。

    Args:
        path: 目标文件路径，相对路径以 ``root`` 为基准。
        old_string: 待替换的原文。
        new_string: 新文本。
        root: 工作目录根。
        replace_all: 是否替换全部出现。
        max_bytes: 允许写入的最大文件字节数。
        max_diff_lines: diff 的最大行数。
        write: 是否真正写盘；``False`` 时只计算 diff（预览阶段）。

    Returns:
        :class:`EditResult`，与 LangChain 无关。
    """
    target = resolve_path(path, root)
    if not target.exists():
        return EditResult(path=str(target), status="not_found", message=f"文件不存在：{target}")
    if target.is_dir():
        return EditResult(path=str(target), status="error", message="目标是目录，不能做文件编辑。")

    size = target.stat().st_size
    if size > max_bytes:
        return EditResult(
            path=str(target),
            status="error",
            message=f"文件过大（{size} 字节 > 上限 {max_bytes} 字节），拒绝编辑。",
        )

    text = target.read_bytes().decode("utf-8", errors="replace")
    result = replace_in_text(
        text,
        old_string,
        new_string,
        replace_all=replace_all,
        path=str(target),
    )
    if not result.ok:
        return result

    matched, _ = _match_variants(text, old_string)
    updated = text.replace(matched, new_string) if replace_all else text.replace(matched, new_string, 1)
    result.diff = build_diff(str(target), text, updated, max_lines=max_diff_lines)

    if write:
        # 用字节写回，避免 Windows 上换行符被改写。
        target.write_bytes(updated.encode("utf-8"))
        result.written = True
    return result


def format_edit_result(result: EditResult) -> str:
    """把纯结果格式化成给模型看的文本（纯函数）。"""
    if not result.ok:
        return f"[file_edit] 未修改：{result.path}\n{result.message}"

    header = "[file_edit] 已写入：" if result.written else "[file_edit] 预览（未写入）："
    tail = (
        ""
        if result.written
        else "\n\n（以上是修改 diff，文件尚未改动；确认无误后再次调用 file_edit 并设置 confirm=true 才会写入。）"
    )
    return f"{header} {result.path}\n{result.diff}{tail}"


@tool(parse_docstring=True)
def file_edit(
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    confirm: bool = False,
    *,
    runtime: ToolRuntime,
) -> str:
    """对文件做精确的局部替换（定位替换，不是整文件重写）。

    默认只返回 diff 预览、不写盘；确认无误后再次调用并设置 confirm=true 才会写入。

    修改文件必须使用本工具；不要用 shell 的 echo/重定向/sed 去写文件。

    Args:
        path: 目标文件路径，相对路径基于工作目录。
        old_string: 被替换的原文片段，必须能在文件中唯一定位。
        new_string: 写入的新内容。
        replace_all: 为真时替换所有出现；默认只在唯一匹配时替换。
        confirm: 为真时真正写入文件；默认仅返回 diff 预览。
    """
    settings = settings_from_runtime(runtime)
    result = apply_edit(
        path,
        old_string,
        new_string,
        root=workspace_root_from_runtime(runtime),
        replace_all=replace_all,
        max_bytes=settings.tool_file_edit_max_bytes,
        max_diff_lines=settings.tool_file_edit_max_diff_lines,
        write=confirm,
    )
    return format_edit_result(result)
