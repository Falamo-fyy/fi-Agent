"""路径工具：跨层共享的纯函数（文件工具与安全中间件共用）。

放在包级而不是某个工具文件里，是为了避免 ``tools/text_search.py`` 依赖
``tools/file_view.py``——同层之间不互相感知，工具才能被单独替换或删减。
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_path(path: str | Path, root: Path) -> Path:
    """把用户给出的路径解析为绝对路径（相对路径以 ``root`` 为基准）。

    Args:
        path: 用户输入的路径，可以是相对路径或绝对路径。
        root: 工作目录根。

    Returns:
        规范化后的绝对路径（不要求路径存在）。
    """
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return Path(os.path.normpath(candidate)).resolve()


def is_within(candidate: Path, roots: list[Path]) -> bool:
    """判断路径是否落在任一允许的根目录内。"""
    for allowed in roots:
        if candidate == allowed or allowed in candidate.parents:
            return True
    return False
