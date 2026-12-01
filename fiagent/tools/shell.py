"""shell 工具：执行一条命令并返回输出（受控的最后手段）。

分层约定（可复用性）：见 ``file_view.py`` 的说明——纯业务逻辑与 ``@tool`` 包装分离。
危险命令的拦截不在本文件里做，而由 safety 中间件统一负责（横切关注点）。

执行模型：

* 前台：单条命令、``shell=True``、工作目录固定为工作目录、超时强杀、输出按上限截断；
  运行期间每 100ms 检查一次中断信号，用户停止时**强杀整棵进程树**并返回"已中断"。
* 后台（``background=True``）：立即返回 ``pid`` 与日志路径，进程登记到
  :mod:`fiagent.processes` 的会话注册表，由 HTTP 停止接口主动结束。
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from ..session.cancellation import TurnCancellation
from ..processes import BACKGROUND_DIR, registry
from ..orchestration.runtime import settings_from_runtime, thread_id_from_runtime, workspace_root_from_runtime

#: 超时被强杀时使用的退出码（与 GNU timeout 一致）。
TIMEOUT_EXIT_CODE = 124
#: 用户主动中断时使用的退出码（与 shell 的 SIGINT 惯例一致）。
CANCELLED_EXIT_CODE = 130
#: 前台命令检查中断/超时的间隔（秒）。足够小以致命，又不至于空转占 CPU。
POLL_INTERVAL = 0.1


@dataclass(slots=True)
class CommandResult:
    """一次命令执行的纯结果。"""

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    truncated: bool = False
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        """命令是否正常结束（未超时、未被中断且退出码为 0）。"""
        return self.exit_code == 0 and not self.timed_out and not self.cancelled


def truncate_output(text: str, limit: int) -> tuple[str, bool]:
    """按字符上限截断输出，返回 ``(文本, 是否被截断)``（纯函数）。

    截断后的总长度不会超过 ``limit``；空间不足以容纳提示语时直接硬截断。
    """
    if limit <= 0:
        return "", bool(text)
    if len(text) <= limit:
        return text, False
    marker = f"...（输出已截断，共 {len(text)} 字符）"
    if len(marker) >= limit:
        return text[:limit], True
    return text[: limit - len(marker)] + marker, True


def run_command(
    command: str,
    *,
    cwd: Path,
    timeout: float,
    max_output_chars: int,
    cancellation: TurnCancellation | None = None,
) -> CommandResult:
    """纯业务逻辑：执行一条命令并截断输出。

    用 ``Popen`` + 短周期 ``communicate`` 代替一次性 ``subprocess.run``：这样运行
    期间能同时观察三件事——进程是否结束、是否超时、是否被用户中断。进程树强杀
    由 :func:`fiagent.processes.kill_process_tree` 负责（``shell=True`` 会多一层 shell）。

    Args:
        command: 要执行的单条命令。
        cwd: 执行目录。
        timeout: 超时时间（秒），超时后强杀子进程。
        max_output_chars: stdout + stderr 的总字符上限。
        cancellation: 本轮中断信号；为 ``None`` 时行为与旧版一致（只受超时约束）。

    Returns:
        :class:`CommandResult`，与 LangChain 无关。
    """
    from ..processes import kill_process_tree

    process = subprocess.Popen(  # noqa: S602 - 命令执行是本工具的职责，安全由中间件兜底
        command,
        shell=True,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
    )
    token = None
    if cancellation is not None:
        token = cancellation.register(lambda: kill_process_tree(process))

    deadline = time.monotonic() + timeout
    try:
        while True:
            if cancellation is not None and cancellation.cancelled:
                kill_process_tree(process)
                stdout, stderr = _drain(process)
                return _build_result(
                    command,
                    stdout,
                    stderr,
                    CANCELLED_EXIT_CODE,
                    max_output_chars,
                    cancelled=True,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                kill_process_tree(process)
                stdout, stderr = _drain(process)
                return _build_result(
                    command,
                    stdout,
                    stderr,
                    TIMEOUT_EXIT_CODE,
                    max_output_chars,
                    timed_out=True,
                )
            try:
                stdout, stderr = process.communicate(timeout=min(POLL_INTERVAL, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if cancellation is not None and token is not None:
            cancellation.revoke(token)

    return _build_result(command, stdout, stderr, process.returncode, max_output_chars)


def _drain(process: subprocess.Popen[str]) -> tuple[str, str]:
    """强杀之后把管道里剩余的输出读干净（避免僵尸进程与丢输出）。"""
    try:
        stdout, stderr = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
    return stdout or "", stderr or ""


def _build_result(
    command: str,
    stdout: str,
    stderr: str,
    exit_code: int,
    max_output_chars: int,
    *,
    timed_out: bool = False,
    cancelled: bool = False,
) -> CommandResult:
    """统一截断并构造结果。"""
    out, truncated_out = truncate_output(stdout, max_output_chars)
    remaining = max(0, max_output_chars - len(out))
    err, truncated_err = truncate_output(stderr, remaining)
    return CommandResult(
        command=command,
        exit_code=exit_code,
        stdout=out,
        stderr=err,
        timed_out=timed_out,
        truncated=truncated_out or truncated_err,
        cancelled=cancelled,
    )


def format_shell_result(result: CommandResult) -> str:
    """把纯结果格式化成给模型看的文本（纯函数）。"""
    if result.cancelled:
        header = "[shell] 已被用户中断"
    else:
        header = f"[shell] exit={result.exit_code}"
        if result.timed_out:
            header += "（命令超时并被终止）"
    parts = [header]
    if result.stdout:
        parts.append(result.stdout.rstrip())
    if result.stderr:
        parts.append(f"[stderr]\n{result.stderr.rstrip()}")
    if not result.stdout and not result.stderr:
        parts.append("（无输出）")
    return "\n".join(parts)


def format_background_result(pid: int, log_path: Path, thread_id: str) -> str:
    """后台启动成功的提示：pid + 日志 + 停止方式（模型也据此告知用户）。"""
    return "\n".join(
        [
            f"[shell] 已在后台启动，pid={pid}",
            f"日志：{log_path}",
            f"停止：POST /api/sessions/{thread_id}/processes/{pid}/stop",
        ]
    )


@tool(parse_docstring=True)
def shell(command: str, background: bool = False, *, runtime: ToolRuntime) -> str:
    """执行一条 shell 命令并返回输出（最后手段）。

    适用场景：运行测试（pytest）、查看 git 状态或差异、安装依赖、查看构建产物。
    禁止场景：用 cat/ls 代替 file_view、用 grep/find 代替 text_search、
    用 echo/重定向/sed 代替 file_edit 写文件。

    Args:
        command: 要执行的单条命令，例如 "pytest -q" 或 "git status"。
        background: 是否转入后台执行。长驻命令（开发服务器、watch）设为 true，
            会立即返回 pid 与日志路径，可用停止接口主动结束；默认 false，
            前台执行期间用户点停止会强杀该命令。
    """
    settings = settings_from_runtime(runtime)
    root = workspace_root_from_runtime(runtime)
    if background:
        thread_id = thread_id_from_runtime(runtime) or "default"
        record = registry.start(
            thread_id,
            command,
            cwd=root,
            log_dir=root / BACKGROUND_DIR,
        )
        return format_background_result(record.pid, record.log_path, thread_id)

    context = getattr(runtime, "context", None)
    cancellation = getattr(context, "cancellation", None)
    result = run_command(
        command,
        cwd=root,
        timeout=settings.tool_shell_timeout_seconds,
        max_output_chars=settings.tool_shell_max_output_chars,
        cancellation=cancellation if isinstance(cancellation, TurnCancellation) else None,
    )
    return format_shell_result(result)
