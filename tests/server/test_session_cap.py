"""单用户会话数量上限：注册表裁剪、清理任务兜底、新建会话路径。

三层覆盖：

* :func:`server.sessions.prune_to_limit`：纯存储逻辑，删除顺序与事务边界；
* :func:`server.retention.enforce_cap`：遍历所有用户目录的兜底裁剪；
* ``POST /api/sessions``：新建后立即裁剪，且不误删刚创建的那条。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from server import retention, sessions
from server.app import create_app
from tests.support import ScriptedChatModel, api_client


# --------------------------------------------------------------- 注册表裁剪
def test_prune_removes_oldest_first(tmp_path: Path) -> None:
    """超出上限时按最后更新时间从早到晚删除，保留最新的 N 条。"""
    registry = tmp_path / "sessions.json"
    for index in range(5):
        sessions.create_session(registry, thread_id=f"u1-{index}", title=f"s{index}")

    evicted = sessions.prune_to_limit(registry, 3)

    assert evicted == ["u1-0", "u1-1"]
    assert {item["id"] for item in sessions.list_sessions(registry)} == {
        "u1-2",
        "u1-3",
        "u1-4",
    }
    assert sessions.count_sessions(registry) == 3


def test_prune_uses_updated_at_not_creation_order(tmp_path: Path) -> None:
    """裁剪判据是 updated_at：最近提问过的旧会话不应被删。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="u1-old", title="旧")
    sessions.create_session(registry, thread_id="u1-new", title="新")
    sessions.touch_session(registry, "u1-old", first_prompt="继续")

    evicted = sessions.prune_to_limit(registry, 1)

    assert evicted == ["u1-new"]
    assert [item["id"] for item in sessions.list_sessions(registry)] == ["u1-old"]


def test_prune_keeps_preserved_threads(tmp_path: Path) -> None:
    """被保护的会话不删，改由下一个最早的会话补位，总数仍裁剪到上限。"""
    registry = tmp_path / "sessions.json"
    for index in range(4):
        sessions.create_session(registry, thread_id=f"u1-{index}")

    evicted = sessions.prune_to_limit(registry, 2, preserve={"u1-0"})

    assert evicted == ["u1-1", "u1-2"]
    assert sessions.count_sessions(registry) == 2
    assert {item["id"] for item in sessions.list_sessions(registry)} == {"u1-0", "u1-3"}


def test_prune_is_noop_below_limit(tmp_path: Path) -> None:
    """未超限、非正数上限、空注册表都不产生删除。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="u1-a")
    sessions.create_session(registry, thread_id="u1-b")

    assert sessions.prune_to_limit(registry, 2) == []
    assert sessions.prune_to_limit(registry, 0) == []
    assert sessions.prune_to_limit(registry, -1) == []
    assert len(sessions.list_sessions(registry)) == 2


def test_prune_also_drops_model_mapping(tmp_path: Path) -> None:
    """被裁剪的会话不能留下 thread→模型映射，否则同 ID 重建会读到旧模型。"""
    registry = tmp_path / "sessions.json"
    sessions.create_session(registry, thread_id="u1-a")
    sessions.create_session(registry, thread_id="u1-b")
    sessions.set_session_model(registry, "u1-a", "gpt-x", "u1")

    assert sessions.prune_to_limit(registry, 1) == ["u1-a"]
    assert sessions.get_session_model(registry, "u1-a") is None
    assert sessions.count_sessions(registry) == 1


# ------------------------------------------------------------- 清理任务兜底
def _settings(state_root: Path, *, max_per_user: int, days: int = 3) -> Settings:
    return Settings(
        _env_file=None,
        agent_state_root=state_root,
        agent_session_retention_days=days,
        agent_session_max_per_user=max_per_user,
    )


def test_enforce_cap_trims_each_user(tmp_path: Path) -> None:
    """每个用户目录独立裁剪，互不影响。"""
    state = tmp_path / "state"
    for user, total in (("u1", 4), ("u2", 1)):
        (state / user).mkdir(parents=True)
        registry = state / user / "sessions.json"
        for index in range(total):
            sessions.create_session(registry, thread_id=f"{user}-{index}")

    removed = retention.enforce_cap(_settings(state, max_per_user=2))

    assert removed == 2
    assert sessions.count_sessions(state / "u1" / "sessions.json") == 2
    assert sessions.count_sessions(state / "u2" / "sessions.json") == 1


def test_enforce_cap_zero_means_unlimited(tmp_path: Path) -> None:
    """上限为 0 时不裁剪（与保留期 0 天表示关闭同一约定）。"""
    state = tmp_path / "state"
    (state / "u1").mkdir(parents=True)
    registry = state / "u1" / "sessions.json"
    for index in range(3):
        sessions.create_session(registry, thread_id=f"u1-{index}")

    assert retention.enforce_cap(_settings(state, max_per_user=0)) == 0
    assert sessions.count_sessions(registry) == 3


def test_enforce_cap_skips_users_without_registry(tmp_path: Path) -> None:
    """没有注册表的目录不应因为清理被建出库文件（清理不产生写盘副作用）。"""
    state = tmp_path / "state"
    (state / "u9").mkdir(parents=True)

    assert retention.enforce_cap(_settings(state, max_per_user=1)) == 0
    assert not (state / "u9" / sessions.DB_NAME).exists()


def test_enforce_cap_honours_protected(tmp_path: Path) -> None:
    """保护集合来自运行中的轮次，裁剪应跳过它们。"""
    state = tmp_path / "state"
    (state / "u1").mkdir(parents=True)
    registry = state / "u1" / "sessions.json"
    for index in range(3):
        sessions.create_session(registry, thread_id=f"u1-{index}")

    removed = retention.enforce_cap(
        _settings(state, max_per_user=1),
        protected=lambda _principal: {"u1-0"},
    )

    assert removed == 2
    assert {item["id"] for item in sessions.list_sessions(registry)} == {"u1-0"}


def test_enforce_cap_deletes_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """被裁掉的会话必须连带删检查点，否则磁盘只增不减。

    只断言"调用到了检查点删除、且参数是该用户目录下的库文件"：真实删除逻辑
    （``_delete_checkpoints``）与保留期清理共用，不在本用例的覆盖范围。
    """
    state = tmp_path / "state"
    (state / "u1").mkdir(parents=True)
    registry = state / "u1" / "sessions.json"
    for index in range(3):
        sessions.create_session(registry, thread_id=f"u1-{index}")

    calls: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        retention,
        "_delete_checkpoints",
        lambda _settings, path, thread_id, **_kw: calls.append((path, thread_id)),
    )

    removed = retention.enforce_cap(_settings(state, max_per_user=1))

    assert removed == 2
    assert [thread for _path, thread in calls] == ["u1-0", "u1-1"]
    assert {path.name for path, _thread in calls} == {"checkpoints.sqlite"}


# --------------------------------------------------------- 新建会话路径裁剪
def _client(tmp_path: Path, *, max_per_user: int) -> TestClient:
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
        agent_session_max_per_user=max_per_user,
    )
    from fiagent.orchestration.factory import build_agent

    checkpointer = build_checkpointer(settings)
    agent = build_agent(
        settings,
        model=ScriptedChatModel(script=[AIMessage(content="ok")]),
        checkpointer=checkpointer,
    )
    return api_client(create_app(settings, checkpointer, agent=agent))


def test_create_session_evicts_oldest(tmp_path: Path) -> None:
    """新建第 N+1 个会话时删掉最早更新的那个，刚创建的一定保留。"""
    client = _client(tmp_path, max_per_user=3)
    created = [client.post("/api/sessions").json()["id"] for _ in range(5)]

    items = [item["id"] for item in client.get("/api/sessions").json()]
    assert len(items) == 3
    assert set(items) == set(created[-3:])
    # 被删的会话再访问是 404，说明注册表行确实没了
    assert client.get(f"/api/sessions/{created[0]}/messages").status_code == 404


def test_cap_does_not_touch_existing_sessions(tmp_path: Path) -> None:
    """上限只裁数量，不改单条会话的读取语义。"""
    client = _client(tmp_path, max_per_user=50)
    thread_id = client.post("/api/sessions").json()["id"]
    assert client.get(f"/api/sessions/{thread_id}/messages").status_code == 200
    assert [item["id"] for item in client.get("/api/sessions").json()] == [thread_id]


def test_default_cap_is_fifty(tmp_path: Path) -> None:
    """产品默认上限 50 条/用户。"""
    settings = Settings(
        _env_file=None,
        agent_state_root=tmp_path / "state",
    )
    assert settings.agent_session_max_per_user == 50
