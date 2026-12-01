"""开发 / 测试环境配置：偏本地、可调试、默认落盘 SQLite。

``ENVIRONMENT=dev`` 与 ``ENVIRONMENT=test`` 都使用本类，区别只在部署侧
是否需要额外覆盖（测试通常显式传 ``_env_file=None`` 或覆盖 DSN）。
"""

from __future__ import annotations

from .base import AppEnv, BaseAppSettings, CheckpointerType


class DevSettings(BaseAppSettings):
    """开发档位：打开调试日志，检查点默认落盘 SQLite。"""

    app_env: AppEnv = "dev"
    debug: bool = True
    log_level: str = "DEBUG"
    checkpointer_type: CheckpointerType = "sqlite"
