"""启动自检：宁可拒绝启动，也不带着危险的工作区 / 状态目录边界运行。

检查对象：

* **工作区根**（``workspace_root``）：Agent 文件工具能触及的范围。不得是盘符根 /
  文件系统根——否则一次误删就会波及整盘。
* **状态根**（``agent_state_root``）：checkpoints 与 sessions.db 的落点。不得是
  盘符根、用户主目录本身，也不得恰好等于工作区根（那会把状态文件直接摊在项目
  根目录，既污染工作区也更容易被误删）。允许位于工作区**内部**——默认值
  ``.fiagent/state`` 就是如此，工作区文件树已把 ``.fiagent`` 列为隐藏目录。

不做"敏感文件"扫描：单用户本地部署里，工作区就是用户自己的项目目录，
``.env`` 之类的文件本来就该在那里；工作区抽屉另有 ``web_workspace_ignore_globs``
隐藏规则负责展示层防护。
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

from fiagent.config import Settings

#: 状态根下不允许直接出现的敏感文件模式（大小写不敏感）。
SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "application-*.yaml",
    "application-*.yml",
    "*.pem",
    "*.key",
    "id_rsa*",
    "*credentials*.json",
)

#: 这些文件即使命中上面的模式也是安全的（配置模板、不含真实凭据）。
ALLOWED_FILES: frozenset[str] = frozenset({".env.example"})


class IsolationConfigError(RuntimeError):
    """工作区 / 状态目录配置不满足边界要求。"""


def package_root() -> Path:
    """fiAgent 仓库根目录（本文件位于 ``<repo>/server/``）。"""
    return Path(__file__).resolve().parents[1]


def _is_anchor(path: Path) -> bool:
    """是否盘符根 / 文件系统根（``D:\\``、``/``）。"""
    return path.parent == path


def _sensitive_children(root: Path) -> list[str]:
    """列出目录下直接存在的敏感文件名。"""
    found: list[str] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.is_file():
            continue
        name = entry.name
        if name in ALLOWED_FILES:
            continue
        lowered = name.lower()
        if any(fnmatch.fnmatch(lowered, pattern.lower()) for pattern in SENSITIVE_PATTERNS):
            found.append(name)
    return sorted(found)


def check_root(path: Path, *, label: str) -> list[str]:
    """检查单个根目录，返回违规原因（空表表示通过）。"""
    problems: list[str] = []
    resolved = path.expanduser()
    if not resolved.is_absolute():
        problems.append(f"{label} 必须是绝对路径：{resolved}")
        return problems
    if _is_anchor(resolved):
        problems.append(f"{label} 不得是盘符根/文件系统根：{resolved}")
    return problems


def run(settings: Settings) -> None:
    """执行全部启动检查。

    Raises:
        IsolationConfigError: 存在任一项违规，消息里逐条列出原因。
    """
    workspace = settings.workspace_root.expanduser()
    state = settings.agent_state_root.expanduser()
    problems = [
        *check_root(workspace, label="工作区根(workspace_root)"),
        *check_root(state, label="状态根(agent_state_root)"),
    ]
    if state == Path.home().resolve():
        problems.append(f"状态根不得是用户主目录本身：{state}")
    if state == workspace:
        problems.append(
            f"状态根不得与工作区根相同：workspace={workspace} state={state}；"
            "请保留默认的 .fiagent/state 或另指定一个子目录"
        )
    for name in _sensitive_children(state):
        problems.append(f"状态根下直接存在敏感文件 {name!r}：{state}")
    if problems:
        detail = "\n".join(f"  - {item}" for item in problems)
        raise IsolationConfigError(
            "工作区 / 状态目录配置不合法，拒绝启动：\n"
            f"{detail}\n"
            "请通过 WORKSPACE_ROOT 指定项目目录（不得是盘符根），"
            "并通过 AGENT_STATE_ROOT 指定专用的状态目录。"
        )
