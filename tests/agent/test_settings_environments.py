"""环境分层配置测试：ENVIRONMENT 选择、默认值、覆盖优先级与启动校验。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import SecretStr

from fiagent.config import CheckpointerConfigError
from fiagent.settings import (
    DevSettings,
    ProdSettings,
    get_settings,
    load_settings,
    validate_settings,
)

#: 会被测试显式操纵的变量；每个用例前清空，避免开发者本地环境串味。
_MANAGED_ENV = (
    "ENVIRONMENT",
    "CHECKPOINTER_TYPE",
    "DEBUG",
    "LOG_LEVEL",
    "APP_NAME",
    "MODEL",
    "MODEL_API_KEY",
    "MODEL_BASE_URL",
    "AGENT_CHECKPOINT_DSN",
)


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """隔离本地 .env 与开发者环境变量，并清掉 get_settings 的进程缓存。"""
    for name in _MANAGED_ENV:
        monkeypatch.delenv(name, raising=False)
    # 配置类默认读取 cwd 下的 .env；切到空目录保证只验证类默认值。
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_environment_unset_uses_dev_settings() -> None:
    """未设置 ENVIRONMENT 时默认 dev：调试日志 + SQLite 检查点。"""
    settings = load_settings()

    assert isinstance(settings, DevSettings)
    assert settings.checkpointer_type == "sqlite"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"


def test_prod_environment_uses_prod_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """ENVIRONMENT=prod 时使用 ProdSettings，检查点默认为 postgres。"""
    monkeypatch.setenv("ENVIRONMENT", "prod")

    settings = load_settings()

    assert isinstance(settings, ProdSettings)
    assert settings.checkpointer_type == "postgres"
    assert settings.debug is False
    assert settings.app_env == "prod"


def test_unknown_environment_raises_with_valid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """未知 ENVIRONMENT 不允许静默回退，错误信息列出合法值。"""
    monkeypatch.setenv("ENVIRONMENT", "staging")

    with pytest.raises(ValueError, match="dev, test, prod"):
        load_settings()


def test_postgres_without_dsn_fails_validation() -> None:
    """postgres 模式没有 DSN 时，启动校验直接失败并给出注入方式。"""
    settings = ProdSettings(_env_file=None)

    with pytest.raises(
        CheckpointerConfigError,
        match="请通过环境变量 AGENT_CHECKPOINT_DSN 注入",
    ):
        validate_settings(settings)


def test_blank_dsn_is_treated_as_missing() -> None:
    """空串 DSN 与 None 等价，不能绕过启动校验。"""
    settings = ProdSettings(_env_file=None, agent_checkpoint_dsn=SecretStr("   "))

    with pytest.raises(CheckpointerConfigError, match="AGENT_CHECKPOINT_DSN"):
        validate_settings(settings)


def test_dsn_injected_passes_validation() -> None:
    """注入 DSN 后 prod 配置通过校验。"""
    settings = ProdSettings(
        _env_file=None,
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/agent"),
    )

    validate_settings(settings)


@pytest.mark.parametrize("checkpointer_type", ["none", "memory", "sqlite"])
def test_prod_rejects_non_postgres_checkpointer(checkpointer_type: str) -> None:
    """生产档位不允许非持久化检查点，环境变量覆盖默认值同样被拒绝。"""
    settings = ProdSettings(_env_file=None, checkpointer_type=checkpointer_type)  # type: ignore[arg-type]

    with pytest.raises(CheckpointerConfigError, match="生产档位要求 CHECKPOINTER_TYPE=postgres"):
        validate_settings(settings)


def test_prod_rejects_weak_durability() -> None:
    """生产档位不允许 async / exit，避免恢复点回退放大副作用重放窗口。"""
    settings = ProdSettings(
        _env_file=None,
        agent_checkpoint_durability="async",
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/agent"),
    )

    with pytest.raises(CheckpointerConfigError, match="AGENT_CHECKPOINT_DURABILITY=sync"):
        validate_settings(settings)


def test_dev_allows_non_persistent_checkpointer() -> None:
    """dev / test 不受生产档位约束。"""
    settings = DevSettings(
        _env_file=None,
        checkpointer_type="memory",
        agent_checkpoint_durability="async",
    )

    validate_settings(settings)


def test_none_checkpointer_with_approval_warns(caplog: pytest.LogCaptureFixture) -> None:
    """none + 人工授权 / 提问工具时给出启动告警（中断没有检查点可写入）。"""
    settings = DevSettings(_env_file=None, checkpointer_type="none")

    with caplog.at_level(logging.WARNING, logger="fiagent.settings.base"):
        validate_settings(settings)

    assert "CHECKPOINTER_TYPE=none" in caplog.text
    assert "interrupt()" in caplog.text


def test_cli_entrypoint_runs_production_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI 也执行启动校验：prod 档位误配时不会进入 REPL。"""
    from fiagent import main as cli

    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("CHECKPOINTER_TYPE", "memory")
    get_settings.cache_clear()

    with pytest.raises(CheckpointerConfigError, match="生产档位要求 CHECKPOINTER_TYPE=postgres"):
        cli.main(["你好"])


def test_process_env_overrides_class_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """进程环境变量优先于类默认值（prod 的 postgres 可被显式覆盖）。"""
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("CHECKPOINTER_TYPE", "sqlite")
    monkeypatch.setenv("LOG_LEVEL", "warning")

    settings = load_settings()

    assert isinstance(settings, ProdSettings)
    assert settings.checkpointer_type == "sqlite"
    assert settings.log_level == "WARNING"
    # 覆盖只改变配置值；启动校验仍按生产档位拒绝该组合。
    with pytest.raises(CheckpointerConfigError, match="生产档位要求"):
        validate_settings(settings)


def test_environment_specific_dotenv_overrides_common(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """dev/test 下 ``.env.test`` 覆盖公共 ``.env``，用于环境差异项。"""
    (tmp_path / ".env").write_text(
        "MODEL=common:model\nCHECKPOINTER_TYPE=memory\n",
        encoding="utf-8",
    )
    (tmp_path / ".env.test").write_text(
        "MODEL=test:model\nCHECKPOINTER_TYPE=sqlite\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENVIRONMENT", "test")

    settings = load_settings()

    assert settings.model == "test:model"
    assert settings.checkpointer_type == "sqlite"


def test_process_env_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """进程环境变量优先级最高，部署时用它覆盖镜像内的 dotenv 文件。"""
    (tmp_path / ".env.test").write_text("MODEL=test:model\n", encoding="utf-8")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL", "env:model")

    settings = load_settings()

    assert settings.model == "env:model"


def test_prod_ignores_dotenv_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """prod 不读任何 dotenv，开发机的 Key / BaseURL 不会带进生产。"""
    (tmp_path / ".env").write_text(
        "MODEL_API_KEY=sk-dev-leak\nMODEL_BASE_URL=https://dev.example.com/v1\n",
        encoding="utf-8",
    )
    (tmp_path / ".env.prod").write_text(
        "MODEL_API_KEY=sk-prod-file-leak\nMODEL_BASE_URL=https://prod-file.example.com/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = load_settings()

    assert settings.model_api_key is None
    assert settings.model_base_url is None
    assert settings.has_model_credentials() is False


def test_prod_credentials_can_be_injected_via_process_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """生产仍允许运维通过进程环境变量 / Secret 注入全局模型凭据。"""
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("MODEL_API_KEY", "sk-prod-secret")
    monkeypatch.setenv("MODEL_BASE_URL", "https://gateway.example.com/v1")

    settings = load_settings()

    assert settings.model_api_key is not None
    assert settings.model_api_key.get_secret_value() == "sk-prod-secret"
    assert settings.model_base_url == "https://gateway.example.com/v1"
    assert settings.has_model_credentials() is True


def test_builtin_model_without_credentials_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """生产未配置凭据时，调用内置模型返回可操作的提示，而不是 SDK 英文报错。"""
    from server.models import ModelNotConfiguredError, ModelRegistry

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = ProdSettings(_env_file=None)
    registry = ModelRegistry(settings)

    with pytest.raises(ModelNotConfiguredError, match="设置模型"):
        registry.agent_for(None)


def test_prod_app_starts_without_model_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """生产没有全局凭据时服务仍能启动，等待用户添加自定义模型。"""
    from server.app import create_app

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # 启动自检不允许工作区/状态目录落在当前工作目录内；把 cwd 放到另一个子目录。
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    settings = ProdSettings(
        _env_file=None,
        # prod 档位硬性要求 postgres；注入假 saver 工厂避免连接真实数据库。
        agent_checkpoint_dsn=SecretStr("postgresql://agent:secret@127.0.0.1:5432/agent"),
        agent_state_root=tmp_path / "state",
        web_frontend_dist=tmp_path / "no-dist",
        web_model_profiles_dir=tmp_path / "profiles",
    )

    app = create_app(settings, checkpointer_for=lambda _principal: object())

    assert app.title.endswith("Web")


def test_get_settings_is_cached_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_settings 只构造一次；环境变化不会热更新（需重启）。"""
    monkeypatch.setenv("ENVIRONMENT", "dev")
    first = get_settings()
    monkeypatch.setenv("ENVIRONMENT", "prod")

    assert get_settings() is first
    assert isinstance(first, DevSettings)


def test_create_app_rejects_postgres_without_dsn() -> None:
    """FastAPI 装配阶段执行启动校验：缺 DSN 时服务起不来。"""
    from server.app import create_app

    with pytest.raises(
        CheckpointerConfigError,
        match="请通过环境变量 AGENT_CHECKPOINT_DSN 注入",
    ):
        create_app(ProdSettings(_env_file=None))
