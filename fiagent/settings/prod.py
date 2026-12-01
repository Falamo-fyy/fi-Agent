"""生产环境配置：关闭调试，检查点默认使用共享 PostgreSQL。

本类**不覆盖** ``agent_checkpoint_dsn``：生产 DSN 必须由进程环境变量
``AGENT_CHECKPOINT_DSN`` 注入（K8s Secret / CI 变量），不得写入仓库或类默认值。
启动校验见 :func:`fiagent.settings.base.validate_settings`。
"""

from __future__ import annotations

from pydantic import SecretStr

from .base import AppEnv, BaseAppSettings, CheckpointerType


class ProdSettings(BaseAppSettings):
    """生产档位：默认 PostgreSQL 检查点，DSN 与模型凭据只从环境变量注入。"""

    app_env: AppEnv = "prod"
    debug: bool = False
    log_level: str = "INFO"
    checkpointer_type: CheckpointerType = "postgres"

    # 生产镜像不内置任何模型凭据：默认值为空，用户通过「设置模型」添加自己的
    # 模型；运维如需提供全局默认模型，必须通过进程环境变量 / K8s Secret 注入。
    model_api_key: SecretStr | None = None
    model_base_url: str | None = None

    @property
    def is_production(self) -> bool:
        """生产档位标记：启动阶段据此容忍“尚未配置模型”。"""
        return True
