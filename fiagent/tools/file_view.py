"""file_view 工具：读取文件内容或列出目录结构。

分层约定（可复用性）：本文件只暴露两样东西——

1. **纯业务逻辑**（:func:`read_target` / :func:`format_view_result`）：
   不依赖 LangChain，可脱离模型单测、可被非 LangChain 编排层复用；
2. ``@tool`` **薄包装**：只做参数校验 → 调用纯逻辑 → 格式化输出。

工具不感知其它工具，也不感知中间件；路径安全由 safety 中间件统一兜底。

签名约定：``runtime: ToolRuntime`` 是 LangChain 1.0 的**显式注入**参数
（运行时自动注入，不进入模型可见 schema）。其中 ``runtime.config`` 即
``RunnableConfig``，``runtime.context.settings`` 即启动时构造一次的配置对象。
不使用隐式的 ``get_config()``。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from ..paths import resolve_path
from ..orchestration.runtime import settings_from_runtime, workspace_root_from_runtime


@dataclass(slots=True)
class ViewResult:
    """一次文件查看的纯结果。"""

    path: str
    # "file" | "directory" | "binary" | "missing" | "invalid"
    kind: str
    content: str = ""
    truncated: bool = False
    total_lines: int = 0
    returned_lines: int = 0
    offset: int = 0

    @property
    def remaining_lines(self) -> int:
        """本次窗口之后仍未返回的行数。"""
        return max(0, self.total_lines - self.offset - self.returned_lines)

    @property
    def skipped_lines(self) -> int:
        """本次窗口之前被 ``offset`` 跳过的行数。"""
        return min(self.offset, self.total_lines)

    @property
    def has_more(self) -> bool:
        """窗口之后是否还有未显示的行。"""
        return self.remaining_lines > 0


def read_target(
    path: str,
    *,
    root: Path,
    max_lines: int,
    max_line_chars: int,
    max_bytes: int,
    binary_sniff_bytes: int,
    offset: int,
    limit: int | None,
) -> ViewResult:
    """纯业务逻辑：读取文件或目录，按窗口截断并记录偏移。

    翻页语义：``offset`` 是 0-based 起始行，``limit`` 是本次最多返回的行数
    （超过 ``max_lines`` 时按 ``max_lines`` 计，避免绕过配置上限）。
    返回结果里的 ``offset`` / ``returned_lines`` 足以算出下一次的 ``offset``。

    Args:
        path: 目标路径，相对路径以 ``root`` 为基准。
        root: 工作目录根。
        max_lines: 单次返回的行数硬上限。
        max_line_chars: 单行最大字符数。
        max_bytes: 允许读取的最大字节数。
        binary_sniff_bytes: 二进制探测时读取的字节数。
        offset: 起始行偏移（0 表示从第一行开始）。
        limit: 本次最多返回的行数；``None`` 表示用满 ``max_lines``。

    Returns:
        :class:`ViewResult`，与 LangChain 无关。
    """
    target = resolve_path(path, root)

    if offset < 0:
        return ViewResult(path=str(target), kind="invalid", content=f"offset 必须 >= 0（收到 {offset}）。")
    if limit is not None and limit <= 0:
        return ViewResult(path=str(target), kind="invalid", content=f"limit 必须 > 0（收到 {limit}）。")

    window = max_lines if limit is None else min(limit, max_lines)

    if not target.exists():
        return ViewResult(path=str(target), kind="missing", content=f"路径不存在：{target}")

    if target.is_dir():
        return _read_directory(
            target,
            max_lines=window,
            max_line_chars=max_line_chars,
            offset=offset,
        )

    size = target.stat().st_size
    if size > max_bytes:
        return ViewResult(
            path=str(target),
            kind="file",
            content=f"文件过大（{size} 字节 > 上限 {max_bytes} 字节），未读取。",
            truncated=True,
        )

    data = target.read_bytes()
    if b"\x00" in data[:binary_sniff_bytes]:
        return ViewResult(
            path=str(target),
            kind="binary",
            content=f"二进制文件（{size} 字节），无法作为文本查看。",
        )

    lines = data.decode("utf-8", errors="replace").splitlines()
    kept = lines[offset : offset + window]
    content = "\n".join(line[:max_line_chars] for line in kept)
    return ViewResult(
        path=str(target),
        kind="file",
        content=content,
        truncated=offset + len(kept) < len(lines),
        total_lines=len(lines),
        returned_lines=len(kept),
        offset=offset,
    )


def format_view_result(result: ViewResult) -> str:
    """把纯结果格式化成给模型看的文本（纯函数）。"""
    header = f"[file_view] {result.path}"
    if result.kind not in {"file", "directory"}:
        return f"{header}\n{result.content}"

    body = result.content
    unit = "行" if result.kind == "file" else "项"
    if result.returned_lines == 0 and (result.total_lines or result.offset):
        # offset 越过末尾：告诉模型真实行数，避免它以为文件是空的。
        body += f"\n\n（offset={result.offset} 已超出末尾：共 {result.total_lines} {unit}。）"
    elif result.has_more or result.skipped_lines:
        first = result.offset + 1
        last = result.offset + result.returned_lines
        parts = [f"显示第 {first}–{last} {unit}，共 {result.total_lines} {unit}"]
        if result.skipped_lines:
            parts.append(f"前 {result.skipped_lines} {unit}未显示")
        if result.has_more:
            parts.append(f"后 {result.remaining_lines} {unit}未显示，继续查看请用 offset={last}")
        body += "\n\n（" + "；".join(parts) + "。）"
    return f"{header}\n{body}"


def _read_directory(target: Path, *, max_lines: int, max_line_chars: int, offset: int) -> ViewResult:
    """列出目录的直接子项（目录在前，按名称排序）。"""
    entries = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    lines = [f"{item.name}/" if item.is_dir() else item.name for item in entries]
    kept = lines[offset : offset + max_lines]
    return ViewResult(
        path=str(target),
        kind="directory",
        content="\n".join(line[:max_line_chars] for line in kept),
        truncated=offset + len(kept) < len(lines),
        total_lines=len(lines),
        returned_lines=len(kept),
        offset=offset,
    )


@tool(parse_docstring=True)
def file_view(
    path: str,
    offset: int = 0,
    limit: int | None = None,
    *,
    runtime: ToolRuntime,
) -> str:
    """读取文件内容，或列出目录下的文件与子目录。

    查看代码、配置、日志时使用本工具；不要用 shell 的 cat/head/tail/ls 绕道。
    输出被截断时，按提示里的 offset 继续读取后面的内容。

    Args:
        path: 目标路径。相对路径基于工作目录；传入目录会列出其直接子项。
        offset: 起始行偏移（从 0 开始）。用于接着上次截断的位置继续查看，默认从第一行开始。
        limit: 本次最多返回多少行（目录则为条目数）。不传则用满默认上限，且不会超过配置上限。
    """
    settings = settings_from_runtime(runtime)
    result = read_target(
        path,
        root=workspace_root_from_runtime(runtime),
        max_lines=settings.tool_file_view_max_lines,
        max_line_chars=settings.tool_file_view_max_line_chars,
        max_bytes=settings.tool_file_view_max_bytes,
        binary_sniff_bytes=settings.tool_file_view_binary_sniff_bytes,
        offset=offset,
        limit=limit,
    )
    return format_view_result(result)
