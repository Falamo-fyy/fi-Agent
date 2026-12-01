"""进程工具：强杀子进程树 + 后台命令注册表。

**为什么必须杀进程树**：``shell=True`` 下真正执行命令的是 shell 的子进程（Windows
是 ``cmd.exe`` 再派生目标程序），只 ``Popen.kill()`` 会留下孤儿进程继续跑。
``taskkill /T``（Windows）与新建进程组 + ``killpg``（POSIX）都能覆盖整棵树。

**后台命令为什么要注册表**：后台进程脱离了这一轮的事件流，用户点"停止"停不到它。
把它登记在按会话隔离的注册表里，停止接口就能按 ``thread_id`` 找到并结束，
也不会出现 A 用户停掉 B 用户进程的越权路径。
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: 后台日志目录（相对工作区）。放在工作区内，用户能在文件树里直接查看。
BACKGROUND_DIR = Path(".fiagent") / "background"


def kill_process_tree(process: subprocess.Popen[Any]) -> None:
    """强制结束进程及其所有子孙进程（幂等，进程已退出时直接返回）。

    调用方通常是取消信号（HTTP 线程），因此 ``taskkill`` 必须带超时：
    不然一个卡住的系统调用会把"停止"本身也挂住。
    """
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass


def _display_path(path: Path, root: Path | None) -> str:
    """日志路径对外只给工作区相对路径（绝对路径不进 API 响应）。"""
    if root is not None:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    return path.name


@dataclass
class BackgroundProcess:
    """一个后台命令的运行态。``process`` 不出现在 :meth:`public` 里。"""

    pid: int
    thread_id: str
    command: str
    started_at: float
    log_path: Path
    process: subprocess.Popen[Any] = field(repr=False)

    @property
    def running(self) -> bool:
        """进程是否仍在运行（``poll()`` 会顺带回收僵尸进程）。"""
        return self.process.poll() is None

    def stop(self) -> None:
        """结束该进程树。"""
        kill_process_tree(self.process)

    def public(self, root: Path | None = None) -> dict[str, Any]:
        """给接口/模型看的最小信息（不含 Popen 句柄）。

        日志路径对外只给工作区相对路径：绝对路径不进 API 响应（与历史消息
        等其它接口的路径清洗约定一致）。
        """
        return {
            "pid": self.pid,
            "command": self.command,
            "started_at": self.started_at,
            "running": self.running,
            "log": _display_path(self.log_path, root),
        }


class BackgroundRegistry:
    """按 ``thread_id`` 隔离的后台进程表（进程内单例，多 worker 需改共享存储）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: dict[str, dict[int, BackgroundProcess]] = {}

    def start(
        self,
        thread_id: str,
        command: str,
        *,
        cwd: Path,
        log_dir: Path,
    ) -> BackgroundProcess:
        """启动后台命令，输出追加到工作区内的日志文件。"""
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"shell-{int(time.time() * 1000)}-{os.getpid()}.log"
        with open(log_path, "ab") as sink:
            process = subprocess.Popen(  # noqa: S602 - 命令执行是本工具的职责
                command,
                shell=True,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
        record = BackgroundProcess(
            pid=process.pid,
            thread_id=thread_id,
            command=command,
            started_at=time.time(),
            log_path=log_path,
            process=process,
        )
        with self._lock:
            self._processes.setdefault(thread_id, {})[record.pid] = record
        return record

    def list(self, thread_id: str) -> list[BackgroundProcess]:
        """该会话登记过的后台进程（含已结束的，``running`` 标明状态）。"""
        with self._lock:
            return list(self._processes.get(thread_id, {}).values())

    def stop(self, thread_id: str, pid: int) -> BackgroundProcess | None:
        """结束指定后台进程，返回被结束的记录；不存在或已结束返回 ``None``。

        返回记录而不是布尔值：调用方需要命令与 pid 去生成通知，若先 ``list()``
        再 ``stop()``，两次调用之间记录可能已被别处删除（``stop`` 会删除条目）。
        """
        record = self._pop(thread_id, pid)
        if record is None:
            return None
        record.stop()
        return record

    def stop_thread(self, thread_id: str) -> int:
        """结束某会话的全部后台进程（删除会话 / 服务关闭时调用）。"""
        with self._lock:
            records = list(self._processes.pop(thread_id, {}).values())
        for record in records:
            record.stop()
        return len(records)

    def stop_all(self) -> int:
        """结束所有后台进程。"""
        with self._lock:
            groups = list(self._processes.values())
            self._processes.clear()
        count = 0
        for group in groups:
            for record in group.values():
                record.stop()
                count += 1
        return count

    def _pop(self, thread_id: str, pid: int) -> BackgroundProcess | None:
        with self._lock:
            group = self._processes.get(thread_id)
            if not group:
                return None
            return group.pop(pid, None)


#: 进程内单例。工具与 HTTP 接口共用同一份，停止接口才能停到工具启动的进程。
registry = BackgroundRegistry()
atexit.register(registry.stop_all)
