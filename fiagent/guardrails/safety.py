"""安全护栏：危险命令拦截 + 路径边界（纯逻辑，供工具调用包装器使用）。

**为什么是横切策略**：安全判定应当对**所有**工具调用统一生效，而不是每个工具各写
一套字符串检查。判定集中在 guardrails，包装链在 orchestration 层统一挂载，
新增规则只改本文件。

本模块不依赖 LangGraph / LangChain，输入是工具名、参数与工作区根，
输出是"拦截原因"或 ``None``，因此可以脱离图单独测试。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from .command_policy import CommandPolicy, find_workspace_escapes
from ..config import Settings
from ..paths import is_within, resolve_path

#: 从命令串里提取"看起来像绝对路径"的片段（用于路径边界检查）。
_COMMAND_PATH_PATTERN = re.compile(r"(?<![\w:])([A-Za-z]:[\\/][^\s\"']+|/(?!/)[^\s\"']+)")

#: URL 先剔除：``https://host/path`` 里的 ``/path`` 不是本地路径。
_URL_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9+.\-]*://[^\s\"']+")

#: 需要按命令内容判定审批的唯一内置工具。
SHELL_TOOL = "shell"


def split_command_tokens(command: str) -> list[str]:
    """把命令拆成 token（支持双引号包裹），纯函数。"""
    tokens = re.findall(r'"[^"]*"|\S+', command)
    return [token.strip('"') for token in tokens]


def is_switch(token: str) -> bool:
    """判断 token 是否是命令行开关而不是路径（纯函数）。

    ``rmdir /s /q build`` 里的 ``/s``、``rm -rf x`` 里的 ``-rf`` 都是开关，
    不能当成绝对路径去做边界检查（否则会被误判为越界路径）。
    """
    if token.startswith("-"):
        return True
    # Windows 风格开关：/s、/q、/f……（不含盘符、不含路径分隔符）
    return len(token) >= 2 and token[0] == "/" and ":" not in token and "/" not in token[1:]


def extract_command_paths(command: str, *, skip_executable: bool = True) -> list[str]:
    """从命令串里提取疑似绝对路径的片段（纯函数；URL 与命令行开关会被先剔除）。

    Args:
        command: 命令串。
        skip_executable: 是否跳过第一个 token（可执行文件本身）。
            解释器（``/usr/bin/python``、``C:\\venv\\Scripts\\python.exe``）通常位于
            工作目录之外，它不是"数据路径"，不应被边界检查拦下。
    """
    without_urls = _URL_PATTERN.sub(" ", command)
    tokens = split_command_tokens(without_urls)
    if skip_executable and tokens:
        tokens = tokens[1:]
    paths: list[str] = []
    for token in tokens:
        if is_switch(token):
            continue
        paths.extend(match.group(1) for match in _COMMAND_PATH_PATTERN.finditer(token))
    return paths


def allowed_roots(settings: Settings, root: Path) -> list[Path]:
    """允许访问的根目录列表。

    运行时根与配置根不一致时，说明本次调用属于"单次运行覆盖工作区"的场景：
    此时**只**允许运行时根，忽略 ``safety_allowed_roots``，否则全局配置的附加目录
    会成为所有运行的共同越权入口。
    """
    roots = [root]
    if root == settings.workspace_root:
        for extra in settings.safety_allowed_roots:
            roots.append(Path(extra).expanduser().resolve())
    return roots


def _normalize_deny_fragment(fragment: str) -> str:
    """把禁止片段规范成 posix 小写、无尾斜杠。"""
    return fragment.strip().replace("\\", "/").rstrip("/").lower()


def matches_deny_fragment(path: str, fragment: str) -> bool:
    """路径是否命中一条禁止片段（纯函数）。

    两类语义，按片段形态区分：

    * **含 ``/`` 的片段按绝对前缀匹配**：``/etc`` 命中 ``/etc/passwd``，
      但不命中 ``src/etc.conf``；``C:/Windows`` 命中 ``C:/Windows/System32``。
      系统目录只可能在文件系统根上出现，按前缀比对才不会误伤同名子目录。
    * **不含 ``/`` 的片段按路径段精确匹配**：``.ssh`` 命中 ``a/.ssh/id_rsa``，
      但不命中 ``a/.sshconfig``。

    早期实现是"子串包含"，会把 ``fiagent/processes.py`` 判成命中 ``/proc``、
    ``src/binz/combine.py`` 判成命中 ``/bin``——合法项目路径被永久拦截，
    而模型只能反复换写法重试，最终把一轮对话拖到超时。
    """
    target = _normalize_deny_fragment(fragment)
    if not target:
        return False
    candidate = path.replace("\\", "/").lower()
    if "/" in target:
        return candidate == target or candidate.startswith(target + "/")
    return target in candidate.split("/")


def check_tool_call(
    tool_name: str,
    args: Mapping[str, Any],
    root: Path,
    *,
    settings: Settings,
    policy: CommandPolicy,
) -> str | None:
    """检查一次工具调用；返回拦截原因，``None`` 表示放行。"""
    if tool_name == SHELL_TOOL:
        command = str(args.get("command", ""))
        reason = check_command(command, settings=settings, policy=policy)
        if reason:
            return reason
        reason = check_command_paths(command, root, settings=settings)
        if reason:
            return reason
        escapes = find_workspace_escapes(command, root)
        if escapes:
            return f"命令 {command!r} 试图离开工作区：{[str(item) for item in escapes]}"

    path_arg = args.get("path")
    if isinstance(path_arg, str) and path_arg:
        return check_path(path_arg, root, settings=settings)

    return None


def check_command(command: str, *, settings: Settings, policy: CommandPolicy) -> str | None:
    """命令是否必须被直接拒绝。

    三层策略由 :class:`~fiagent.guardrails.command_policy.CommandPolicy` 统一判定：

    * ``deny``（绝对禁止）→ 这里直接拒绝；
    * ``approve``（需人工授权）→ 交给审批节点挂起询问用户；
      若审批被停用，则退化为拒绝（宁可不做，也不静默执行）。
    """
    decision = policy.evaluate(command)
    if decision.action == "deny":
        return decision.reason
    if decision.action == "approve":
        if settings.middleware_enable_approval:
            return None
        return f"该命令需要人工授权，但审批已停用：{command!r}"
    return None


def check_command_paths(command: str, root: Path, *, settings: Settings) -> str | None:
    """命令里出现的绝对路径是否越界或命中禁止片段。

    deny-list 是按命令**形态**拦截（如 ``rm -rf``），这里补一层按**路径**的拦截：
    即使命令形态不在 deny-list 里，只要它要碰工作目录之外的绝对路径，也会被挡下。
    """
    if not settings.safety_check_paths_in_commands:
        return None
    roots = allowed_roots(settings, root)
    for raw in extract_command_paths(command):
        # URL 不是本地路径
        if "://" in raw:
            continue
        for fragment in settings.safety_deny_path_fragments:
            if matches_deny_fragment(raw, fragment):
                return f"命令 {command!r} 涉及禁止路径 {raw!r}"
        if not is_within(resolve_path(raw, root), roots):
            return f"命令 {command!r} 涉及越界路径 {raw!r}"
    return None


def check_path(path: str, root: Path, *, settings: Settings) -> str | None:
    """路径是否越界或命中禁止片段。"""
    roots = allowed_roots(settings, root)
    candidate = resolve_path(path, root)

    if not is_within(candidate, roots):
        return f"路径 {path!r} 超出允许的根目录 {[str(item) for item in roots]}"

    normalized = candidate.as_posix()
    for fragment in settings.safety_deny_path_fragments:
        if matches_deny_fragment(normalized, fragment):
            return f"路径 {path!r} 命中禁止片段 {fragment!r}"
    return None
