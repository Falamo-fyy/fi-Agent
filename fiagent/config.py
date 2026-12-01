"""配置层兼容入口：具体实现已拆分到 :mod:`fiagent.settings`。

历史上本模块直接定义 ``Settings`` 与 ``get_settings``；引入环境分层后，
真正的字段与默认值在 ``fiagent/settings/base.py``（公共值）、``dev.py`` 与
``prod.py``（环境差异），本模块只做 re-export，保证既有导入路径不变。

分层约束（强维护性）：

* 本模块**不得** import 任何工具 / 编排 / Agent 代码。依赖方向永远是
  ``main → orchestration.factory → {orchestration, tools, prompts} → config → settings``。
* 业务代码禁止直接读取 ``os.environ``；新增配置项只改 ``fiagent/settings/base.py``
  + ``.env.example``。
* 敏感值统一用 ``SecretStr`` 包裹，避免在日志、异常回显中泄露。
"""

from __future__ import annotations

from .settings import (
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
    DevSettings,
    ModelCredentials,
    ProdSettings,
    Settings,
    configure_logging,
    get_settings,
    load_settings,
    validate_settings,
)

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
    "ModelCredentials",
    "ProdSettings",
    "Settings",
    "WEB_WORKSPACE_ALWAYS_VISIBLE_FILES",
    "configure_logging",
    "get_settings",
    "load_settings",
    "validate_settings",
]
