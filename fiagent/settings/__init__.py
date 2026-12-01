"""环境分层配置入口。

``ENVIRONMENT`` 取值决定使用哪套默认值：

=============  ======================  ==========================================
ENVIRONMENT    配置类                  关键差异
=============  ======================  ==========================================
``dev``（默认） :class:`DevSettings`     DEBUG / LOG_LEVEL=DEBUG / sqlite
``test``        :class:`DevSettings`    与 dev 相同，测试可再显式覆盖
``prod``        :class:`ProdSettings`   postgres；DSN 必须由环境变量注入
=============  ======================  ==========================================

进程环境变量、环境专属 dotenv（``.env.<ENVIRONMENT>``）、公共 ``.env``
与类默认值的优先级从高到低为：

1. 进程环境变量 / K8s Secret / CI 变量；
2. ``.env.<ENVIRONMENT>``（仅 dev/test，如 ``.env.dev``；不存在则跳过）；
3. ``.env``（仅 dev/test）；
4. 环境配置类的字段默认值。

``prod`` 档位**不读取任何 dotenv 文件**，避免开发机的真实 Key 被带进生产。

未知的 ``ENVIRONMENT`` **不会**静默回退到 dev，而是在启动阶段直接抛
``ValueError``。业务代码统一使用 :func:`get_settings`（带缓存），不要在函数
内部反复实例化。修改配置后需要重启进程；本模块不提供运行时热更新。
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from .base import (
    DEFAULT_APPROVAL_COMMAND_PATTERNS,
    DEFAULT_DENY_COMMAND_PATTERNS,
    DEFAULT_DENY_PATH_FRAGMENTS,
    DEFAULT_IGNORE_DIRS,
    DEFAULT_IGNORE_GLOBS,
    DEFAULT_WEB_WORKSPACE_IGNORE_GLOBS,
    WEB_WORKSPACE_ALWAYS_VISIBLE_FILES,
    AppEnv,
    BaseAppSettings,
    CacheBackendType,
    CheckpointerConfigError,
    CheckpointerType,
    ModelCredentials,
    validate_settings,
)
from .dev import DevSettings
from .prod import ProdSettings

#: 兼容既有导入：``from fiagent.config import Settings`` 仍是公共配置基类。
Settings = BaseAppSettings

#: 环境开关 → 配置类。值顺序同时用于错误信息里的“合法值”列表。
ENVIRONMENT_SETTINGS: dict[str, type[BaseAppSettings]] = {
    "dev": DevSettings,
    "test": DevSettings,
    "prod": ProdSettings,
}

VALID_ENVIRONMENTS: tuple[str, ...] = tuple(ENVIRONMENT_SETTINGS)


def _env_files(environment: str) -> tuple[str, ...] | None:
    """返回要加载的 dotenv 文件；后加载的文件覆盖先加载的。

    * ``dev`` / ``test``：公共 ``.env`` + 环境专属 ``.env.<environment>``；
    * ``prod``：**不读任何 dotenv**，只接受进程环境变量 / K8s Secret。
      这样开发机上的 ``.env``（可能含真实 Key）不会被带进生产。

    文件不存在时 pydantic-settings 会自动跳过，因此不需要提前判断。
    """
    if environment == "prod":
        return None
    return (".env", f".env.{environment}")


def load_settings() -> BaseAppSettings:
    """按 ``ENVIRONMENT`` 选择配置类并实例化。

    ``ENVIRONMENT`` 未设置或为空时按 ``dev`` 处理；未知值立即抛
    ``ValueError``，并列出合法值，避免"拼错环境名却静默跑在 dev"。
    ``dev`` / ``test`` 读取 ``.env`` → ``.env.<environment>``；``prod`` 不读
    dotenv，只接受进程环境变量 / K8s Secret。

    Raises:
        ValueError: ``ENVIRONMENT`` 不是合法值。
    """
    raw = os.getenv("ENVIRONMENT", "dev")
    environment = raw.strip().lower() or "dev"
    settings_cls = ENVIRONMENT_SETTINGS.get(environment)
    if settings_cls is None:
        valid = ", ".join(VALID_ENVIRONMENTS)
        raise ValueError(
            f"未知 ENVIRONMENT={raw!r}；合法值：{valid}。"
            "请设置 ENVIRONMENT=dev|test|prod 后重启服务。"
        )
    return settings_cls(_env_file=_env_files(environment))


@lru_cache(maxsize=1)
def get_settings() -> BaseAppSettings:
    """返回进程级配置单例（供 FastAPI Depends 与业务代码使用）。

    使用 ``lru_cache`` 保证同一进程只构造一次；测试中修改环境变量后
    调用 ``get_settings.cache_clear()`` 再取新实例。
    """
    return load_settings()


def configure_logging(settings: BaseAppSettings) -> None:
    """按配置初始化根日志级别（仅入口层调用，库代码不调用）。

    ``basicConfig`` 在已有 handler 时不会重复添加；这里额外设置根 logger
    级别，保证测试/嵌入场景下也能生效。
    """
    level = logging.DEBUG if settings.debug else getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger().setLevel(level)


__all__ = [
    "AppEnv",
    "BaseAppSettings",
    "CacheBackendType",
    "CheckpointerConfigError",
    "CheckpointerType",
    "DEFAULT_APPROVAL_COMMAND_PATTERNS",
    "DEFAULT_DENY_COMMAND_PATTERNS",
    "DEFAULT_DENY_PATH_FRAGMENTS",
    "DEFAULT_IGNORE_DIRS",
    "DEFAULT_IGNORE_GLOBS",
    "DEFAULT_WEB_WORKSPACE_IGNORE_GLOBS",
    "DevSettings",
    "ENVIRONMENT_SETTINGS",
    "ModelCredentials",
    "ProdSettings",
    "Settings",
    "VALID_ENVIRONMENTS",
    "WEB_WORKSPACE_ALWAYS_VISIBLE_FILES",
    "configure_logging",
    "get_settings",
    "load_settings",
    "validate_settings",
]
