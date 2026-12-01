"""配置层测试：默认值、环境变量覆盖、敏感值处理。"""

from __future__ import annotations

from fiagent.config import Settings


def test_defaults_are_centralised() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_env == "dev"
    assert settings.model == "openai:gpt-4o-mini"
    assert settings.tool_shell_max_output_chars == 8000
    assert settings.tool_file_view_max_lines == 120
    assert settings.middleware_enable_safety is True


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("MODEL", "anthropic:claude-sonnet-4")
    monkeypatch.setenv("TOOL_ENABLE_SHELL", "true")
    monkeypatch.setenv("APP_ENV", "staging")
    settings = Settings(_env_file=None)
    assert settings.model == "anthropic:claude-sonnet-4"
    assert settings.tool_enable_shell is True
    assert settings.app_env == "staging"


def test_secret_is_not_leaked_in_repr(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "sk-super-secret")
    settings = Settings(_env_file=None)
    assert settings.model_api_key is not None
    assert settings.model_api_key.get_secret_value() == "sk-super-secret"
    assert "sk-super-secret" not in repr(settings)


def test_workspace_root_is_absolute(tmp_path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    assert settings.workspace_root.is_absolute()


def test_empty_model_is_rejected() -> None:
    try:
        Settings(_env_file=None, model="  ")
    except ValueError as exc:
        assert "model" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("空模型标识应当被拒绝")
