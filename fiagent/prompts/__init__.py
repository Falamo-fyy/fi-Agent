"""提示词层：只放纯函数，不含 I/O 与全局状态。"""

from .system import build_system_prompt

__all__ = ["build_system_prompt"]
