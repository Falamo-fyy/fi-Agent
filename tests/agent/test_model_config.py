"""模型接入测试：模型标识、参数与 base_url（中转站）都来自配置。"""

from __future__ import annotations

import pytest

from fiagent.orchestration.factory import build_model
from fiagent.config import Settings


def test_official_endpoint_uses_no_base_url() -> None:
    model = build_model(Settings(_env_file=None, model="openai:gpt-4o-mini"))
    assert getattr(model, "openai_api_base", None) is None


def test_base_url_is_passed_to_the_sdk() -> None:
    """中转站 / 自建网关：base_url 透传给厂商 SDK。"""
    settings = Settings(
        _env_file=None,
        model="openai:gpt-4o-mini",
        model_base_url="https://api.example.com/v1",
        model_api_key="sk-relay",
    )
    model = build_model(settings)
    assert getattr(model, "openai_api_base", None) == "https://api.example.com/v1"
    assert model.openai_api_key.get_secret_value() == "sk-relay"


def test_relay_custom_model_name_is_preserved() -> None:
    """中转站自定义模型名（含厂商前缀）原样传给 SDK。"""
    settings = Settings(
        _env_file=None,
        model="openai:claude-3-5-sonnet-20241022",
        model_base_url="https://api.example.com/v1",
    )
    model = build_model(settings)
    assert model.model_name == "claude-3-5-sonnet-20241022"


def test_model_parameters_come_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        model="openai:gpt-4o-mini",
        model_temperature=0.3,
        model_timeout=12.0,
        model_max_retries=1,
    )
    model = build_model(settings)
    assert model.temperature == 0.3
    assert model.request_timeout == 12.0
    assert model.max_retries == 1


def test_provider_prefix_selects_the_sdk() -> None:
    """provider 前缀决定用哪个厂商 SDK（此处只验证前缀被正确解析）。"""
    model = build_model(Settings(_env_file=None, model="openai:gpt-4.1-mini"))
    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == "gpt-4.1-mini"


def test_anthropic_provider_accepts_base_url() -> None:
    """Anthropic 原生协议端点（中转站）：base_url 是 anthropic_api_url 的别名。"""
    pytest.importorskip("langchain_anthropic")
    settings = Settings(
        _env_file=None,
        model="anthropic:claude-3-5-sonnet-20241022",
        model_base_url="https://relay.example.com",
        model_api_key="sk-ant-test",
    )
    model = build_model(settings)
    assert type(model).__name__ == "ChatAnthropic"
    assert model.anthropic_api_url == "https://relay.example.com"
