"""会话级待注入通知：把"后台命令被用户结束"转交给下一轮的模型。

后台命令刻意脱离事件流——它启动的那一轮早就结束了，用户在抽屉面板里点「结束」
时往往没有正在运行的轮次可写。在停止接口里直接 ``update_state`` 又可能与正在
运行的 super-step 并发写同一份 checkpoint（历史分叉）。所以先把通知缓存在进程内，
由下一轮对话在拿到会话互斥之后、启动 Agent 之前统一注入，那时写 checkpoint 是
安全的，模型由此知道该后台命令已被用户终止。

缓冲的读写分两步：:meth:`ThreadNotices.peek` 只读，:meth:`ThreadNotices.discard`
才丢弃。写入失败或写入时机不安全时保留通知，留到下一次再注入；一步取走会让
瞬时失败变成永久丢失。

进程内单例：与后台进程注册表（``fiagent.processes.registry``）同一约束，多 worker
部署时各自只看得到自己收到的通知。
"""

from __future__ import annotations

import threading

#: 每个会话最多缓存的通知条数，超出丢弃最旧的（正常使用远达不到）。
MAX_NOTICES_PER_THREAD = 20

#: 通知里展示的命令长度上限。命令由模型生成、长度不受限，而通知会长期留在
#: checkpoint 里随每轮请求重复计入上下文。
MAX_COMMAND_CHARS = 200


def format_process_stopped(command: str, pid: int) -> str:
    """生成"后台命令被用户结束"的通知文本。

    命令折叠为单行并截断：多行脚本会把一条通知撑成多行，超长命令会让
    checkpoint 里多出一条千字符以上的历史消息。
    """
    flat = " ".join(command.split())
    shown = flat if len(flat) <= MAX_COMMAND_CHARS else flat[:MAX_COMMAND_CHARS] + "…"
    return (
        f"[后台命令已结束] 用户结束了后台命令「{shown}」（pid {pid}）；"
        "该进程已终止，输出日志仍保留在工作区。"
    )


class ThreadNotices:
    """``thread_id → [通知文本]`` 的线程安全缓冲。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._notices: dict[str, list[str]] = {}

    def push(self, thread_id: str, text: str) -> None:
        """记一条通知；同一会话超量时丢弃最旧的。"""
        with self._lock:
            bucket = self._notices.setdefault(thread_id, [])
            bucket.append(text)
            if len(bucket) > MAX_NOTICES_PER_THREAD:
                del bucket[: len(bucket) - MAX_NOTICES_PER_THREAD]

    def peek(self, thread_id: str) -> list[str]:
        """读出该会话的全部通知但不丢弃（没有则空表）。

        返回副本：调用方在锁外逐条写入 checkpoint，期间可能有新的 ``push``。
        """
        with self._lock:
            return list(self._notices.get(thread_id, ()))

    def discard(self, thread_id: str, count: int | None = None) -> None:
        """丢弃最旧的 ``count`` 条通知；``count`` 为 ``None`` 表示全部。

        正常路径是"``peek`` → 写入成功 → 按写入条数 ``discard``"，因此新
        ``push`` 进来的通知不会被误删。
        """
        with self._lock:
            bucket = self._notices.get(thread_id)
            if not bucket:
                return
            if count is None or count >= len(bucket):
                del self._notices[thread_id]
                return
            del bucket[:count]
