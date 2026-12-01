"""工作目录浏览：右侧抽屉的只读数据源（文件树 + 文件内容）。

与 :mod:`server.sessions` 同层——全部是**与 Web 框架无关的纯文件逻辑**，
HTTP 状态码与错误文案由 :mod:`server.app` 的路由负责。

Agent 的 :mod:`fiagent.guardrails.safety` 只守着模型发起的工具调用；抽屉是浏览器
直连的新入口，因此这里独立实现三道边界：

1. **路径边界**：所有路径 resolve 后必须仍落在 ``workspace_root`` 内。
   ``resolve()`` 会展开符号链接，指向工作目录之外的软链同样会被拒绝；
   递归列目录时也逐个校验，不会顺着软链爬出根目录。
2. **忽略规则同时作用于列树与读文件**：树里隐藏的 ``.env`` 等敏感文件，
   不能靠直接拼 ``/api/workspace/file?path=`` 读到。
3. **体积上限**：树有深度 / 节点数上限，文件有字节 / 行数上限，
   二进制文件只返回说明、不返回正文。
"""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from fiagent.config import WEB_WORKSPACE_ALWAYS_VISIBLE_FILES
from fiagent.paths import is_within, resolve_path

#: 二进制探测时读取的字节数（与 file_view 工具同量级）。
BINARY_SNIFF_BYTES = 8192


def is_ignored_name(
    name: str,
    *,
    ignore_dirs: list[str],
    ignore_globs: list[str],
) -> bool:
    """单个路径段是否应被抽屉隐藏（纯函数，大小写不敏感）。

    ``.env.example`` 是配置模板、不含真实密钥，即使命中 ``.env*`` 也保留，
    方便在抽屉里直接查看有哪些配置项。
    """
    if name in WEB_WORKSPACE_ALWAYS_VISIBLE_FILES:
        return False
    lowered = name.lower()
    if any(lowered == item.lower() for item in ignore_dirs):
        return True
    return any(fnmatch(lowered, pattern.lower()) for pattern in ignore_globs)


def is_ignored_path(
    relative: Path,
    *,
    ignore_dirs: list[str],
    ignore_globs: list[str],
) -> bool:
    """相对路径的任一段命中忽略规则即返回 ``True``（读文件前调用）。"""
    return any(
        is_ignored_name(part, ignore_dirs=ignore_dirs, ignore_globs=ignore_globs)
        for part in relative.parts
    )


def build_tree(
    root: Path,
    *,
    ignore_dirs: list[str],
    ignore_globs: list[str],
    max_depth: int,
    max_nodes: int,
) -> dict[str, Any]:
    """构造工作目录树（一次性返回，前端负责展开 / 筛选）。

    Returns:
        ``{name, path, type, absolute, children, truncated, total_nodes}``；
        节点数或深度触顶时 ``truncated=True``，被截断的目录带 ``has_more``。
    """
    resolved_root = root.expanduser().resolve()
    state: dict[str, Any] = {"count": 0, "truncated": False}
    children = _walk(
        resolved_root,
        resolved_root,
        depth=1,
        ignore_dirs=ignore_dirs,
        ignore_globs=ignore_globs,
        max_depth=max_depth,
        max_nodes=max_nodes,
        state=state,
    )
    return {
        "name": resolved_root.name or str(resolved_root),
        "path": "",
        "type": "dir",
        "absolute": str(resolved_root),
        "children": children,
        "truncated": state["truncated"],
        "total_nodes": state["count"],
    }


def _walk(
    directory: Path,
    root: Path,
    *,
    depth: int,
    ignore_dirs: list[str],
    ignore_globs: list[str],
    max_depth: int,
    max_nodes: int,
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    """列出一个目录的直接子项，并按需递归（目录在前、按名称排序）。"""
    try:
        entries = sorted(
            directory.iterdir(),
            key=lambda item: (not item.is_dir(), item.name.lower()),
        )
    except OSError:
        # 无权限 / 目录被并发删除：当作空目录，不让整个抽屉挂掉。
        return []

    result: list[dict[str, Any]] = []
    for item in entries:
        if state["count"] >= max_nodes:
            state["truncated"] = True
            break
        if is_ignored_name(item.name, ignore_dirs=ignore_dirs, ignore_globs=ignore_globs):
            continue
        try:
            # 软链可能指向工作目录之外；resolve() 之后越界的一律跳过。
            if not is_within(item.resolve(), [root]):
                continue
            is_dir = item.is_dir()
        except OSError:
            continue

        state["count"] += 1
        node: dict[str, Any] = {
            "name": item.name,
            "path": item.relative_to(root).as_posix(),
            "type": "dir" if is_dir else "file",
        }
        if is_dir:
            if depth < max_depth:
                node["children"] = _walk(
                    item,
                    root,
                    depth=depth + 1,
                    ignore_dirs=ignore_dirs,
                    ignore_globs=ignore_globs,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                    state=state,
                )
            else:
                node["children"] = []
                try:
                    if any(item.iterdir()):
                        node["has_more"] = True
                        state["truncated"] = True
                except OSError:
                    pass
        else:
            try:
                node["size"] = item.stat().st_size
            except OSError:
                node["size"] = 0
        result.append(node)
    return result


def read_file(
    path: str,
    root: Path,
    *,
    ignore_dirs: list[str],
    ignore_globs: list[str],
    max_bytes: int,
    max_lines: int,
) -> dict[str, Any]:
    """读取单个文件的文本预览。

    不抛异常：越界 / 被忽略 / 不存在 / 是目录 / 过大 / 二进制都用 ``kind``
    表达，路由再把前四种映射成对应的 HTTP 错误。
    """
    resolved_root = root.expanduser().resolve()
    target = resolve_path(path or ".", resolved_root)
    name = target.name
    relative_text = path or "."
    base = {
        "path": relative_text,
        "name": name,
        "content": "",
        "size": 0,
        "total_lines": 0,
        "returned_lines": 0,
        "truncated": False,
        "message": "",
    }

    if not is_within(target, [resolved_root]):
        return {**base, "kind": "forbidden", "message": "路径超出工作目录"}
    relative = target.relative_to(resolved_root)
    if is_ignored_path(relative, ignore_dirs=ignore_dirs, ignore_globs=ignore_globs):
        return {**base, "kind": "forbidden", "message": "该文件被工作区隐藏规则排除"}
    if not target.exists():
        return {**base, "kind": "missing", "message": "文件不存在"}
    if target.is_dir():
        return {**base, "kind": "directory", "message": "这是目录，请展开文件树查看"}

    try:
        size = target.stat().st_size
        data = target.read_bytes()
    except OSError as exc:
        return {**base, "kind": "error", "message": f"读取失败：{exc}"}

    if size > max_bytes:
        return {
            **base,
            "kind": "too_large",
            "size": size,
            "message": f"文件过大（{size} 字节 > 上限 {max_bytes} 字节），未读取。",
        }
    if b"\x00" in data[:BINARY_SNIFF_BYTES]:
        return {
            **base,
            "kind": "binary",
            "size": size,
            "message": f"二进制文件（{size} 字节），无法作为文本查看。",
        }

    lines = data.decode("utf-8", errors="replace").splitlines()
    kept = lines[:max_lines]
    return {
        **base,
        "kind": "file",
        "content": "\n".join(kept),
        "size": size,
        "total_lines": len(lines),
        "returned_lines": len(kept),
        "truncated": len(kept) < len(lines),
    }
