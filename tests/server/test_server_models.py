"""模型选择测试：可选清单、模型覆盖、按会话记忆（不联网、不消耗 token）。

覆盖三层：

* ``ModelRegistry`` 的纯逻辑（清单归一、未知模型、实例缓存、thread 记忆）；
* ``build_model(settings, model_name)`` 的模型覆盖；
* ``GET /api/models`` 与 ``POST /api/chat`` 的 ``model`` 字段（含未知模型 400）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent, build_model
from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from server.app import create_app
from server.models import (
    ModelRegistry,
    ThreadOwnershipError,
    UnknownModelError,
    label_of,
    normalize_ids,
)
from tests.support import ScriptedChatModel, api_client

DEFAULT_MODEL = "openai:gpt-4o-mini"
ALT_MODELS = ["openai:gpt-4o", "anthropic:claude-sonnet-4-5"]


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "workspace_root": tmp_path,
        "model": DEFAULT_MODEL,
        "model_options": list(ALT_MODELS),
        "checkpointer_type": "memory",
        "web_sessions_path": tmp_path / "sessions.json",
        "web_frontend_dist": tmp_path / "no-dist",
        # 隔离本机真实的自定义模型目录，否则 /api/models 会读到用户数据
        "web_model_profiles_dir": tmp_path / "profiles",
        "agent_state_root": tmp_path / "state",
    }
    values.update(overrides)
    return Settings(**values)


def _client(tmp_path: Path, model) -> TestClient:
    settings = _settings(tmp_path)
    checkpointer = build_checkpointer(settings)
    agent = build_agent(settings, model=model, checkpointer=checkpointer)
    return api_client(create_app(settings, checkpointer, agent=agent))


def _new_thread(client: TestClient) -> str:
    return str(client.post("/api/sessions").json()["id"])


def _parse_sse(text: str) -> list[dict]:
    import json

    return [
        json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


# ------------------------------------------------------------------ 纯逻辑
def test_normalize_ids_keeps_order_and_drops_duplicates() -> None:
    assert normalize_ids([DEFAULT_MODEL, " openai:gpt-4o ", "", DEFAULT_MODEL]) == [
        DEFAULT_MODEL,
        "openai:gpt-4o",
    ]


def test_label_drops_provider_prefix() -> None:
    assert label_of(DEFAULT_MODEL) == "gpt-4o-mini"
    # 裸模型名原样返回
    assert label_of("gpt-4o-mini") == "gpt-4o-mini"


def test_registry_hides_builtin_models_when_user_has_none(tmp_path: Path) -> None:
    """没有任何自定义模型时只保留配置里的默认项（否则下拉框为空）。"""
    settings = _settings(tmp_path, model_options=list(ALT_MODELS) + [DEFAULT_MODEL])
    registry = ModelRegistry(settings)
    assert registry.ids == [DEFAULT_MODEL, *ALT_MODELS]
    assert [item["id"] for item in registry.available()] == [DEFAULT_MODEL]
    assert registry.default_for() == DEFAULT_MODEL
    assert registry.resolve(None) == DEFAULT_MODEL
    assert registry.resolve(ALT_MODELS[0]) == ALT_MODELS[0]


def test_registry_without_options_has_single_choice(tmp_path: Path) -> None:
    """MODEL_OPTIONS 留空时下拉框只有配置里的一个模型，行为与改造前一致。"""
    registry = ModelRegistry(_settings(tmp_path, model_options=[]))
    assert registry.ids == [DEFAULT_MODEL]
    assert [item["id"] for item in registry.available()] == [DEFAULT_MODEL]
    assert registry.resolve(None) == DEFAULT_MODEL


def test_registry_rejects_unknown_model(tmp_path: Path) -> None:
    registry = ModelRegistry(_settings(tmp_path))
    with pytest.raises(UnknownModelError) as excinfo:
        registry.resolve("openai:not-configured")
    assert "openai:not-configured" in str(excinfo.value)


def test_registry_caches_one_agent_per_model(tmp_path: Path) -> None:
    built: list[str] = []

    def builder(model_id: str) -> object:
        built.append(model_id)
        return object()

    registry = ModelRegistry(_settings(tmp_path), builder=builder)
    first = registry.agent_for("openai:gpt-4o")
    assert registry.agent_for("openai:gpt-4o") is first
    assert registry.agent_for("anthropic:claude-sonnet-4-5") is not first
    assert built == ["openai:gpt-4o", "anthropic:claude-sonnet-4-5"]


def test_registry_remembers_model_per_thread(tmp_path: Path) -> None:
    registry = ModelRegistry(_settings(tmp_path), builder=lambda _id: object())
    registry.remember("t1", "openai:gpt-4o")
    assert registry.model_for("t1") == "openai:gpt-4o"
    # 没有记忆 → 默认
    assert registry.model_for("t2") == DEFAULT_MODEL
    registry.forget("t1")
    assert registry.model_for("t1") == DEFAULT_MODEL


def test_registry_restores_model_mapping_from_sessions_db(tmp_path: Path) -> None:
    """新 ModelRegistry（模拟进程重启）从 sessions.db 读回会话的模型选择。"""
    settings = _settings(tmp_path)
    path = settings.web_sessions_path
    first = ModelRegistry(
        settings,
        builder=lambda _id: object(),
        sessions_path_for=lambda _principal: path,
    )
    first.remember("t1", "openai:gpt-4o")

    restarted = ModelRegistry(
        settings,
        builder=lambda _id: object(),
        sessions_path_for=lambda _principal: path,
    )
    assert restarted.model_for("t1") == "openai:gpt-4o"
    assert restarted.principal_for("t1") == "default"


def test_registry_rejects_cross_principal_persisted_mapping(tmp_path: Path) -> None:
    """持久化记录里的 principal 与请求不符时抛归属错误，不回落到默认模型。"""
    settings = _settings(tmp_path)
    path = settings.web_sessions_path
    first = ModelRegistry(
        settings, builder=lambda _id: object(), sessions_path_for=lambda _p: path
    )
    first.remember("t1", "openai:gpt-4o", principal="u1")

    restarted = ModelRegistry(
        settings, builder=lambda _id: object(), sessions_path_for=lambda _p: path
    )
    with pytest.raises(ThreadOwnershipError):
        restarted.model_for("t1", principal="u2")


def test_registry_forget_removes_persisted_mapping(tmp_path: Path) -> None:
    """forget 同时清掉注册表里的映射，重建实例后不会读回旧模型。"""
    settings = _settings(tmp_path)
    path = settings.web_sessions_path
    first = ModelRegistry(
        settings, builder=lambda _id: object(), sessions_path_for=lambda _p: path
    )
    first.remember("t1", "openai:gpt-4o")
    first.forget("t1")

    restarted = ModelRegistry(
        settings, builder=lambda _id: object(), sessions_path_for=lambda _p: path
    )
    assert restarted.model_for("t1") == DEFAULT_MODEL


def test_build_model_accepts_model_override() -> None:
    """模型名逐次覆盖；base_url / key / 温度仍来自配置。"""
    settings = Settings(
        _env_file=None,
        model=DEFAULT_MODEL,
        model_base_url="https://api.example.com/v1",
        model_api_key="sk-relay",
        model_temperature=0.2,
    )
    model = build_model(settings, "openai:gpt-4.1")
    assert model.model_name == "gpt-4.1"
    assert getattr(model, "openai_api_base", None) == "https://api.example.com/v1"
    assert model.temperature == 0.2
    # 不传覆盖时仍用配置里的模型
    assert build_model(settings).model_name == "gpt-4o-mini"


# ------------------------------------------------------------------ HTTP
def test_models_endpoint_hides_builtin_choices(tmp_path: Path) -> None:
    """没有自定义模型时只给出配置里的默认项，MODEL_OPTIONS 不再进入下拉框。"""
    client = _client(tmp_path, ScriptedChatModel(script=[]))
    body = client.get("/api/models").json()
    assert body["default"] == DEFAULT_MODEL
    assert [item["id"] for item in body["models"]] == [DEFAULT_MODEL]
    assert body["models"][0]["label"] == "gpt-4o-mini"


def test_chat_accepts_selected_model(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[AIMessage(content="你好。", id="a1")]))
    thread_id = _new_thread(client)
    with client.stream(
        "POST",
        "/api/chat",
        json={"thread_id": thread_id, "prompt": "在吗", "model": "openai:gpt-4o"},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["content"] == "你好。"


def test_chat_rejects_unknown_model(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[]))
    response = client.post(
        "/api/chat",
        json={"thread_id": _new_thread(client), "prompt": "在吗", "model": "openai:not-configured"},
    )
    assert response.status_code == 400
    assert "openai:not-configured" in response.json()["detail"]


def test_chat_without_model_uses_default(tmp_path: Path) -> None:
    """省略 model 字段（旧前端 / 脚本调用）仍然可用。"""
    client = _client(tmp_path, ScriptedChatModel(script=[AIMessage(content="好。", id="a1")]))
    with client.stream(
        "POST", "/api/chat", json={"thread_id": _new_thread(client), "prompt": "hi"}
    ) as response:
        assert response.status_code == 200
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "done"
