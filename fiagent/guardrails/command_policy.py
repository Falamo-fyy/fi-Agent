"""shell 命令的三层策略判定：放行 / 绝对禁止 / 需人工审批。

这是**共享的纯逻辑**：safety 中间件（绝对禁止）与 approval 中间件（人工审批）
消费同一份判定结果，避免两处各写一套正则导致口径不一致。

三层优先级：

1. **allow**（白名单）：``safety_allowed_command_patterns``——精确放行个别命令；
2. **deny**（绝对禁止）：``safety_deny_command_patterns``——命中即拒绝，审批也不放行；
3. **approve**（需人工审批）：``safety_approval_command_patterns``——挂起 Agent，
   由用户决定批准还是拒绝。

判定是**纯函数**：同一命令在任何时候、任何进程里都得到同一结论——
这一点是必需的，因为审批中断在恢复时会重新求值。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..config import Settings
from ..paths import is_within, resolve_path

CommandAction = Literal["allow", "deny", "approve"]


@dataclass(frozen=True)
class CommandDecision:
    """一条命令的判定结果。"""

    action: CommandAction
    reason: str = ""

    @property
    def blocked(self) -> bool:
        """是否必须阻止执行（绝对禁止）。"""
        return self.action == "deny"

    @property
    def needs_approval(self) -> bool:
        """是否需要人工审批。"""
        return self.action == "approve"


class CommandPolicy:
    """按配置判定一条 shell 命令该放行、该拒绝、还是该申请授权。"""

    def __init__(self, settings: Settings) -> None:
        self._allow = _compile(settings.safety_allowed_command_patterns)
        self._deny = _compile(settings.safety_deny_command_patterns)
        self._approval = _compile(settings.safety_approval_command_patterns)

    def evaluate(self, command: str) -> CommandDecision:
        """判定一条命令。

        Args:
            command: 完整命令串。

        Returns:
            :class:`CommandDecision`。
        """
        for pattern in self._allow:
            if pattern.search(command):
                return CommandDecision("allow", f"命中放行规则 {pattern.pattern!r}")

        for pattern in self._deny:
            if pattern.search(command):
                return CommandDecision(
                    "deny",
                    f"命令命中禁止模式 {pattern.pattern!r}：{command!r}",
                )

        for pattern in self._approval:
            if pattern.search(command):
                return CommandDecision(
                    "approve",
                    f"命令命中需授权模式 {pattern.pattern!r}：{command!r}",
                )

        return CommandDecision("allow")


def _compile(patterns: list[str]) -> list[re.Pattern[str]]:
    """把配置里的正则编译成匹配器（忽略非法正则，避免启动即崩）。"""
    compiled: list[re.Pattern[str]] = []
    for pattern in patterns:
        try:
            compiled.append(re.compile(pattern, re.IGNORECASE))
        except re.error:
            continue
    return compiled


# --------------------------------------------------------------------------- 工作区边界
#: 会改变"后续命令执行目录"的动词。``cd`` 到工作区外之后再执行任何命令，
#: 等价于把工作目录边界整体搬走，因此必须单独拦截。
_CD_PATTERN = re.compile(
    r"(?<![\w.-])(?:cd|chdir|pushd|set-location)(?![\w.-])\s+"
    r"(?P<target>\"[^\"]*\"|'[^']*'|[^\s;&|]+)",
    re.IGNORECASE,
)

#: 重定向与写入目标（``>``、``>>``、``2>``、``&>``）。``>&2`` / ``2>&1`` 这类
#: 句柄复制不是文件写入，用 ``(?!&)`` 排除。
_REDIRECT_PATTERN = re.compile(
    r"(?:\d*|&)>{1,2}(?!&)\s*(?P<target>\"[^\"]*\"|'[^']*'|[^\s;&|]+)"
)

#: 与工作区无关、允许出现的"黑洞"目标（跨平台写法）。
_WRITE_SINKS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "nul", "$null", "/dev/tty"})


def _unquote(token: str) -> str:
    return token.strip().strip("\"'")


def find_workspace_escapes(command: str, root: Path) -> list[str]:
    """找出命令里"离开工作区"的目标路径（纯函数）。

    覆盖两类：``cd`` 类命令的目标目录、重定向的写入目标。两者都先按工作区
    解析（:func:`fiagent.paths.resolve_path` 会展开符号链接），再用
    :func:`fiagent.paths.is_within` 判定；落在工作区外的目标一律视为越界。

    已知限制：扫描基于原始命令串，不做完整 shell 解析。引号内出现的 ``>``
    也会被当作重定向（例如 ``python -c "print(1>2)"``）——这是**偏保守**的
    误判，代价是模型需要改写命令，不会造成越权写入。如需放宽，应改为接入
    真正的 shell 词法分析，而不是在正则上打补丁。
    """
    escapes: list[str] = []
    for pattern in (_CD_PATTERN, _REDIRECT_PATTERN):
        for match in pattern.finditer(command):
            raw = _unquote(match.group("target"))
            if not raw or raw.startswith("-"):
                continue
            if raw.lower() in _WRITE_SINKS:
                continue
            candidate = resolve_path(raw, root)
            if not is_within(candidate, [root]):
                escapes.append(raw)
    return escapes
