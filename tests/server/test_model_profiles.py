"""自定义模型（按用户隔离）测试：存储层、装配层、REST 接口。

全部使用假模型 / 不联网；API Key 只做字符串断言，不写入真实配置文件。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_model
from fiagent.config import ModelCredentials, Settings
from fiagent.orchestration.runtime import build_checkpointer
from server import crypto
from server.app import create_app
from server.model_profiles import (
    InvalidPrincipalError,
    InvalidProfileError,
    ModelProfileStore,
)
from server.models import ModelRegistry, ThreadOwnershipError, UnknownModelError
from tests.support import ChunkedChatModel, api_client

#: 身份不再由请求头提供（请求头里的用户标识一律被忽略），这里保留空字典
#: 只是为了让既有调用点不必逐个改签名参数；真正决定 identity 的是 client 的
#: ``principal``（写进签名原文）。
HEADER: dict[str, str] = {}
OTHER_HEADER: dict[str, str] = {}
PAYLOAD = {
    "label": "我的中转站",
    "provider": "openai",
    "model_name": "gpt-4o-mini",
    "context_length": 128_000,
    "base_url": "https://relay.example.com/v1",
    "api_key": "sk-custom-secret",
}


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "workspace_root": tmp_path,
        "model": "openai:gpt-4o-mini",
        "model_options": ["openai:gpt-4o"],
        "model_base_url": "https://global.example.com/v1",
        "model_api_key": "sk-global",
        "checkpointer_type": "memory",
        "web_sessions_path": tmp_path / "sessions.json",
        "web_frontend_dist": tmp_path / "no-dist",
        "web_model_profiles_dir": tmp_path / "profiles",
        "agent_state_root": tmp_path / "state",
    }
    values.update(overrides)
    return Settings(**values)


def _app(tmp_path: Path, model: ChunkedChatModel | None = None):
    from fiagent.orchestration.factory import build_agent

    settings = _settings(tmp_path)
    fake = model or ChunkedChatModel(script=[AIMessage(content="完成")])
    checkpointer = build_checkpointer(settings)
    agent = build_agent(settings, model=fake, checkpointer=checkpointer)
    return create_app(settings, checkpointer, agent=agent)


def _client(
    tmp_path: Path,
    model: ChunkedChatModel | None = None,
) -> TestClient:
    return api_client(_app(tmp_path, model))


# ------------------------------------------------------------------ 存储层
def test_principal_validation_blocks_path_traversal(tmp_path: Path) -> None:
    store = ModelProfileStore(tmp_path)
    for bad in ("../escape", "a/b", "user name", "x" * 65):
        with pytest.raises(InvalidPrincipalError):
            store.list(bad)
    assert store.list("user_a-1") == []
    # 空值等价于缺省用户（请求头没带时走 default），属于合法输入
    from server.model_profiles import validate_principal

    assert validate_principal("") == "default"


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("label", "", "显示名"),
        ("provider", "gemini", "API 格式"),
        ("model_name", "bad name", "模型名"),
        ("model_name", "openai:x", "模型名"),
        ("base_url", "ftp://host/v1", "baseURL"),
        ("base_url", "not-a-url", "baseURL"),
        ("api_key", "sk-a\nsk-b", "API Key"),
        ("context_length", -1, "上下文长度"),
        ("context_length", 10_000_001, "上下文长度"),
        ("context_length", "abc", "上下文长度"),
        ("max_tokens", -1, "最大输出长度"),
        ("max_tokens", 1_000_001, "最大输出长度"),
        ("max_tokens", "abc", "最大输出长度"),
    ],
)
def test_payload_validation(tmp_path: Path, field: str, value: str, match: str) -> None:
    store = ModelProfileStore(tmp_path)
    payload = {**PAYLOAD, field: value}
    with pytest.raises(InvalidProfileError, match=match):
        store.create("user-a", payload)


def test_crud_is_isolated_and_never_exposes_key(tmp_path: Path) -> None:
    store = ModelProfileStore(tmp_path / "profiles")
    created = store.create("user-a", PAYLOAD)

    assert created.id.startswith("custom:")
    assert created.target == "openai:gpt-4o-mini"
    public = store.describe("user-a")[0]
    assert "api_key" not in public and public["has_api_key"] is True
    assert public["context_length"] == 128_000
    assert store.describe("user-b") == []

    # 更新时 api_key 留空 = 保留原值；格式可切到 Claude
    updated = store.update(
        "user-a",
        created.id,
        {**PAYLOAD, "provider": "anthropic", "model_name": "claude-sonnet-4-5", "api_key": ""},
    )
    assert updated is not None
    assert updated.target == "anthropic:claude-sonnet-4-5"
    assert updated.api_key == PAYLOAD["api_key"]

    # 不能删别人的配置
    assert store.delete("user-b", created.id) is False
    assert store.delete("user-a", created.id) is True
    assert store.list("user-a") == []


def test_context_length_is_optional_and_persisted(tmp_path: Path) -> None:
    """上下文长度可留空；填写后落盘并在脱敏响应里回显，旧配置缺省为 None。"""
    root = tmp_path / "profiles"
    store = ModelProfileStore(root)

    without = store.create("user-a", {**PAYLOAD, "context_length": None})
    assert without.context_length is None
    assert store.describe("user-a")[0]["context_length"] is None

    with_value = store.create("user-a", {**PAYLOAD, "context_length": "64000"})
    assert with_value.context_length == 64_000
    assert ModelProfileStore(root).get("user-a", with_value.id).context_length == 64_000

    # 更新时清空 = 回到未指定，不沿用旧值
    updated = store.update(
        "user-a",
        with_value.id,
        {**PAYLOAD, "context_length": "", "api_key": ""},
    )
    assert updated is not None and updated.context_length is None


def test_max_tokens_is_optional_and_persisted(tmp_path: Path) -> None:
    """最大输出长度可留空；填写后落盘并在脱敏响应里回显，旧配置缺省为 None。"""
    root = tmp_path / "profiles"
    store = ModelProfileStore(root)

    without = store.create("user-a", {**PAYLOAD, "max_tokens": None})
    assert without.max_tokens is None
    assert store.describe("user-a")[0]["max_tokens"] is None

    # 数字字符串也能收敛（前端 InputNumber 可能提交字符串形态）
    with_value = store.create("user-a", {**PAYLOAD, "max_tokens": "16000"})
    assert with_value.max_tokens == 16_000
    assert ModelProfileStore(root).get("user-a", with_value.id).max_tokens == 16_000

    # 更新时清空 = 回到未指定，不沿用旧值
    updated = store.update(
        "user-a",
        with_value.id,
        {**PAYLOAD, "max_tokens": "", "api_key": ""},
    )
    assert updated is not None and updated.max_tokens is None


def test_corrupted_file_is_tolerated(tmp_path: Path) -> None:
    path = tmp_path / "user-a" / "models.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    store = ModelProfileStore(tmp_path)
    assert store.list("user-a") == []
    assert store.create("user-a", PAYLOAD).id.startswith("custom:")


def test_api_key_is_encrypted_on_disk_and_roundtrips(tmp_path: Path) -> None:
    """落盘内容不含明文密钥；用同一密钥文件重建 store 仍能取回。"""
    root = tmp_path / "profiles"
    store = ModelProfileStore(root)
    created = store.create("user-a", PAYLOAD)

    raw = (root / "user-a" / "models.json").read_text(encoding="utf-8")
    assert PAYLOAD["api_key"] not in raw
    assert "api_key_enc" in raw
    assert (root / ".models.key").exists()

    reopened = ModelProfileStore(root)
    loaded = reopened.get("user-a", created.id)
    assert loaded is not None and loaded.api_key == PAYLOAD["api_key"]


def test_plaintext_key_is_migrated_on_first_read(tmp_path: Path) -> None:
    """历史明文 models.json 在首次读取时重写为密文，不丢配置。"""
    root = tmp_path / "profiles"
    path = root / "user-a" / "models.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "profiles": [
                    {
                        "id": "custom:abcd1234",
                        "label": "旧配置",
                        "provider": "openai",
                        "model_name": "gpt-4o-mini",
                        "base_url": "",
                        "api_key": "sk-legacy-plain",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = ModelProfileStore(root)
    profiles = store.list("user-a")
    assert profiles[0].api_key == "sk-legacy-plain"

    raw = path.read_text(encoding="utf-8")
    assert "sk-legacy-plain" not in raw
    assert "api_key_enc" in raw


def test_key_rotation_keeps_ciphertext_on_unrelated_write(tmp_path: Path) -> None:
    """主密钥轮换后，无关写入不得把解不开的密文覆盖成空串。

    回归目标：``_read`` 曾把解密失败的条目读成 ``api_key=""``，随后任何
    一次写入（新增 / 删除 / 改名）都会把该条目重新加密成空串，密文永久丢失。
    """
    root = tmp_path / "profiles"
    old = ModelProfileStore(root, key=crypto.derive_key("old-secret"))
    created = old.create("user-a", PAYLOAD)
    before = json.loads((root / "user-a" / "models.json").read_text(encoding="utf-8"))
    original_cipher = before["profiles"][0]["api_key_enc"]

    rotated = ModelProfileStore(root, key=crypto.derive_key("new-secret"))
    rotated.create("user-a", {**PAYLOAD, "label": "轮换后新增"})

    after = json.loads((root / "user-a" / "models.json").read_text(encoding="utf-8"))
    kept = next(item for item in after["profiles"] if item["id"] == created.id)
    assert kept["api_key_enc"] == original_cipher

    # 换回原密钥仍能取回原文，说明密文没有被破坏
    restored = ModelProfileStore(root, key=crypto.derive_key("old-secret"))
    loaded = restored.get("user-a", created.id)
    assert loaded is not None and loaded.api_key == PAYLOAD["api_key"]


def test_key_rotation_keeps_ciphertext_on_update(tmp_path: Path) -> None:
    """留空 api_key 的更新沿用原密文，不重新加密也不清空。"""
    root = tmp_path / "profiles"
    old = ModelProfileStore(root, key=crypto.derive_key("old-secret"))
    created = old.create("user-a", PAYLOAD)
    before = json.loads((root / "user-a" / "models.json").read_text(encoding="utf-8"))

    rotated = ModelProfileStore(root, key=crypto.derive_key("new-secret"))
    rotated.update("user-a", created.id, {**PAYLOAD, "label": "改名", "api_key": ""})

    after = json.loads((root / "user-a" / "models.json").read_text(encoding="utf-8"))
    assert after["profiles"][0]["label"] == "改名"
    assert after["profiles"][0]["api_key_enc"] == before["profiles"][0]["api_key_enc"]

    # 补填新密钥时才替换密文，并用当前密钥可解
    rotated.update("user-a", created.id, {**PAYLOAD, "api_key": "sk-new-secret"})
    reloaded = rotated.get("user-a", created.id)
    assert reloaded is not None and reloaded.api_key == "sk-new-secret"



# ------------------------------------------------------------------ 装配层
def test_build_model_credentials_override_global_settings() -> None:
    settings = _settings(Path("."))
    model = build_model(
        settings,
        "openai:gpt-4o",
        credentials=ModelCredentials(api_key="sk-custom", base_url="https://custom.example.com/v1"),
    )
    assert model.model_name == "gpt-4o"
    assert model.openai_api_base == "https://custom.example.com/v1"
    assert model.openai_api_key.get_secret_value() == "sk-custom"

    # 缺省行为不变：仍用全局配置
    default = build_model(settings, "openai:gpt-4.1")
    assert default.openai_api_base == "https://global.example.com/v1"

    # 空凭据 = SDK 默认端点，不继承全局 base_url
    empty = build_model(settings, "openai:gpt-4.1", credentials=ModelCredentials())
    assert empty.openai_api_base is None


def test_build_model_context_length_sets_profile() -> None:
    """自定义模型的上下文长度写入 LangChain profile.max_input_tokens。"""
    settings = _settings(Path("."))
    model = build_model(
        settings,
        "openai:gpt-4o",
        credentials=ModelCredentials(api_key="sk-custom"),
        context_length=32_000,
    )
    # 显式值覆盖 models.dev 里的厂商默认值（GPT-4o 默认 128000）
    assert model.profile["max_input_tokens"] == 32_000


def test_build_model_max_tokens_overrides_global(tmp_path: Path) -> None:
    """按模型配置的最大输出长度优先于全局 MODEL_MAX_TOKENS；缺省回退全局。"""
    settings = _settings(Path("."), model_max_tokens=8000)
    override = build_model(
        settings,
        "anthropic:claude-sonnet-4-5",
        credentials=ModelCredentials(api_key="sk-custom"),
        max_tokens=16_000,
    )
    assert override.max_tokens == 16_000

    # profile 未指定（None）→ 回退全局配置
    fallback = build_model(
        settings,
        "anthropic:claude-sonnet-4-5",
        credentials=ModelCredentials(api_key="sk-custom"),
    )
    assert fallback.max_tokens == 8000

    # 全局也未配置 → 不传该参数，SDK 按自己的默认值（已知模型取档案默认）
    unset = build_model(
        _settings(Path(".")),
        "anthropic:claude-sonnet-4-5",
        credentials=ModelCredentials(api_key="sk-custom"),
    )
    from langchain_anthropic import ChatAnthropic

    sdk_default = ChatAnthropic(model_name="claude-sonnet-4-5", api_key="sk-custom")
    assert unset.max_tokens == sdk_default.max_tokens


def test_build_model_anthropic_format() -> None:
    settings = _settings(Path("."))
    model = build_model(
        settings,
        "anthropic:claude-sonnet-4-5",
        credentials=ModelCredentials(api_key="sk-ant-custom", base_url="https://ant.example.com"),
    )
    assert type(model).__name__ == "ChatAnthropic"
    assert model.anthropic_api_url == "https://ant.example.com"
    assert model.anthropic_api_key.get_secret_value() == "sk-ant-custom"


def test_registry_custom_ids_are_scoped_to_principal(tmp_path: Path) -> None:
    store = ModelProfileStore(tmp_path / "profiles")
    profile = store.create("user-a", PAYLOAD)
    registry = ModelRegistry(_settings(tmp_path), builder=lambda _id: object(), profiles=store)

    assert [item["id"] for item in registry.available("user-a")] == [profile.id]
    assert registry.available("user-a")[0]["custom"] is True
    assert registry.default_for("user-a") == profile.id
    # 别的用户没有自定义模型：只剩配置里的默认项，且内置选项不再暴露
    assert [item["id"] for item in registry.available("user-b")] == ["openai:gpt-4o-mini"]
    assert registry.default_for("user-b") == "openai:gpt-4o-mini"
    assert registry.resolve(profile.id, "user-a") == profile.id
    with pytest.raises(UnknownModelError):
        registry.resolve(profile.id, "user-b")


def test_registry_caches_by_principal_and_model(tmp_path: Path) -> None:
    store = ModelProfileStore(tmp_path / "profiles")
    profile = store.create("user-a", PAYLOAD)
    built: list[str] = []

    def builder(model_id: str) -> object:
        built.append(model_id)
        return object()

    registry = ModelRegistry(_settings(tmp_path), builder=builder, profiles=store)
    first = registry.agent_for(profile.id, principal="user-a")
    assert registry.agent_for(profile.id, principal="user-a") is first
    registry.evict("user-a", profile.id)
    assert registry.agent_for(profile.id, principal="user-a") is not first

    registry.remember("t1", profile.id, principal="user-a")
    assert registry.model_for("t1", principal="user-a") == profile.id
    assert registry.principal_for("t1", principal="user-a") == "user-a"
    assert registry.agent_for_thread("t1", principal="user-a") is not None

    # 会话记忆不再是"谁都能取"的公共表：换一个 principal 访问即报归属错误。
    with pytest.raises(ThreadOwnershipError):
        registry.model_for("t1", principal="user-b")
    with pytest.raises(ThreadOwnershipError):
        registry.agent_for_thread("t1", principal="user-b")


def test_model_for_falls_back_to_custom_model_with_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """重启后记忆丢失且无全局凭据时，回落到该用户第一个可用的自定义模型。

    生产默认不带 MODEL_API_KEY，服务重启会清空 thread → 模型的映射；若直接
    回落到内置默认模型，历史读取与审批恢复会因缺凭据而失败。
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = _settings(tmp_path, model_api_key=None, model_base_url=None)
    store = ModelProfileStore(tmp_path / "profiles")
    profile = store.create("user-a", PAYLOAD)
    registry = ModelRegistry(settings, builder=lambda _id: object(), profiles=store)

    assert registry.model_for("restarted-thread", principal="user-a") == profile.id
    assert registry.agent_for_thread("restarted-thread", principal="user-a") is not None


def test_model_for_keeps_default_when_it_has_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """全局默认模型有凭据时，不因存在自定义模型而改变默认行为。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    settings = _settings(tmp_path, model_api_key=None)
    store = ModelProfileStore(tmp_path / "profiles")
    store.create("user-a", PAYLOAD)
    registry = ModelRegistry(settings, builder=lambda _id: object(), profiles=store)

    assert registry.model_for("restarted-thread", principal="user-a") == "openai:gpt-4o-mini"


# ------------------------------------------------------------------ REST
def test_profiles_api_crud_and_redaction(tmp_path: Path) -> None:
    client = _client(tmp_path)

    created = client.post("/api/model-profiles", json=PAYLOAD, headers=HEADER)
    assert created.status_code == 200
    body = created.json()
    assert body["id"].startswith("custom:")
    assert "api_key" not in body and body["has_api_key"] is True

    listing = client.get("/api/models", headers=HEADER).json()
    assert [item["id"] for item in listing["models"]] == [body["id"]]
    assert listing["default"] == body["id"]
    assert {item["id"] for item in listing["providers"]} == {"openai", "anthropic"}
    assert "sk-custom-secret" not in json.dumps(listing, ensure_ascii=False)

    updated = client.put(
        f"/api/model-profiles/{body['id']}",
        json={**PAYLOAD, "label": "改名", "api_key": ""},
        headers=HEADER,
    )
    assert updated.status_code == 200 and updated.json()["label"] == "改名"
    # 留空 = 保留原密钥
    assert updated.json()["has_api_key"] is True

    assert client.delete(f"/api/model-profiles/{body['id']}", headers=HEADER).json() == {"removed": True}
    assert client.delete(f"/api/model-profiles/{body['id']}", headers=HEADER).status_code == 404


def test_profiles_api_validation(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/models").status_code == 200
    assert (
        client.post(
            "/api/model-profiles",
            json={**PAYLOAD, "provider": "gemini"},
            headers=HEADER,
        ).status_code
        == 400
    )
    assert (
        client.put("/api/model-profiles/custom:missing", json=PAYLOAD, headers=HEADER).status_code
        == 404
    )


def test_chat_accepts_custom_model(tmp_path: Path) -> None:
    client = _client(tmp_path)
    profile_id = client.post("/api/model-profiles", json=PAYLOAD, headers=HEADER).json()["id"]

    thread_id = client.post("/api/sessions").json()["id"]
    with client.stream(
        "POST",
        "/api/chat",
        json={"thread_id": thread_id, "prompt": "你好", "model": profile_id},
        headers=HEADER,
    ) as response:
        assert response.status_code == 200
        events = [
            json.loads(line[len("data: "):])
            for line in "".join(response.iter_text()).splitlines()
            if line.startswith("data: ")
        ]
    assert events[-1]["type"] == "done"
    assert client.get(f"/api/sessions/{thread_id}/messages").status_code == 200
