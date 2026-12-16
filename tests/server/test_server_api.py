"""Web API（server.app）集成测试：TestClient 驱动，不联网、不消耗真实 token。

覆盖：健康检查 / 会话 CRUD / SSE 对话流 / 审批挂起与恢复 / 历史恢复 /
静态托管开关。
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from server.app import create_app
from tests.support import (
    ChunkedChatModel,
    ScriptedChatModel,
    ThinkingChatModel,
    api_client,
)


def _settings(tmp_path: Path, *, trace_enabled: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
        trace_enabled=trace_enabled,
    )


def _user_root(tmp_path: Path) -> Path:
    """当前工作区根：单用户本地部署下就是配置里的 ``workspace_root``。"""
    return tmp_path


def _new_thread(client) -> str:
    """走真实流程创建会话：thread_id 只能由服务端生成。"""
    created = client.post("/api/sessions").json()
    return str(created["id"])


def _client(tmp_path: Path, model, *, trace_enabled: bool = False) -> TestClient:
    settings = _settings(tmp_path, trace_enabled=trace_enabled)
    agent = build_agent_injected(settings, model)
    return api_client(create_app(settings, build_checkpointer(settings), agent=agent))


def build_agent_injected(settings: Settings, model):
    from fiagent.orchestration.factory import build_agent

    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def _parse_sse(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


# ------------------------------------------------------------------ 基础与会话
def test_health(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[]))
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_session_crud(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[]))

    created = client.post("/api/sessions").json()
    assert created["id"]

    items = client.get("/api/sessions").json()
    assert [item["id"] for item in items] == [created["id"]]

    renamed = client.patch(f"/api/sessions/{created['id']}", json={"title": "改名了"}).json()
    assert renamed["title"] == "改名了"

    assert client.delete(f"/api/sessions/{created['id']}").json() == {"removed": True}
    assert client.get("/api/sessions").json() == []
    # 已删除的会话再删：与"不存在"统一口径，返回 404（不再区分 removed=False，
    # 否则 404/200 的差异会泄露"这条记录曾经存在"）。
    assert client.delete(f"/api/sessions/{created['id']}").status_code == 404

    assert client.patch("/api/sessions/ghost", json={"title": "x"}).status_code == 404


# ------------------------------------------------------------------ SSE 对话
def test_chat_streams_events_and_records_history(tmp_path: Path) -> None:
    (tmp_path / "ws" / "u1").mkdir(parents=True)
    (_user_root(tmp_path) / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "file_view", "args": {"path": "app.py"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="文件内容是 VALUE = 1。", id="a1"),
        ]
    )
    client = _client(tmp_path, model)
    thread_id = _new_thread(client)

    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "看看 app.py"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse("".join(response.iter_text()))

    types = [event["type"] for event in events]
    assert types[:3] == ["step", "tool_call", "tool_result"]
    assert types[3] == "step"
    assert types[-1] == "done"
    assert "".join(e["content"] for e in events[4:-1]) == "文件内容是 VALUE = 1。"

    # 会话被注册，标题取自首条提问
    sessions = client.get("/api/sessions").json()
    assert len(sessions) == 1 and sessions[0]["title"].startswith("看看 app.py")

    # 历史恢复：用户提问 + 助手中间步（含工具调用）+ 最终回答；无挂起审批
    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["pending_approval"] == []
    roles = [message["role"] for message in history["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert history["messages"][0]["content"] == "看看 app.py"
    assert history["messages"][1]["tool_calls"][0]["name"] == "file_view"
    assert "VALUE = 1" in history["messages"][2]["content"]
    assert history["messages"][3]["content"] == "文件内容是 VALUE = 1。"


def test_history_includes_reasoning(tmp_path: Path) -> None:
    """思考链随历史一起返回：SSE 发 ``reasoning``，历史消息带 ``reasoning`` 字段。"""
    model = ThinkingChatModel(script=[AIMessage(content="结论。", id="a1")])
    client = _client(tmp_path, model)
    thread_id = _new_thread(client)

    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "想一下"}) as response:
        events = _parse_sse("".join(response.iter_text()))

    types = [event["type"] for event in events]
    assert types[0] == "step"
    assert types[1] == "reasoning"
    assert "".join(e["content"] for e in events if e["type"] == "reasoning") == model.reasoning

    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assistant = history["messages"][-1]
    assert assistant["role"] == "assistant"
    assert assistant["reasoning"] == model.reasoning
    assert assistant["content"] == "结论。"


def test_chat_rejects_empty_prompt(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[]))
    thread_id = _new_thread(client)
    response = client.post("/api/chat", json={"thread_id": thread_id, "prompt": ""})
    assert response.status_code == 422


# ------------------------------------------------------------------ 审批
def test_approval_suspend_approve_resume(tmp_path: Path) -> None:
    build = _user_root(tmp_path) / "build"
    build.mkdir(parents=True)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "rmdir /s /q build"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已删除 build 目录。", id="a1"),
        ]
    )
    client = _client(tmp_path, model)
    thread_id = _new_thread(client)

    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "删掉 build 目录"}) as response:
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "approval_required"
    assert build.exists(), "挂起期间目录必须还在"

    # 挂起状态独立可查（前端刷新恢复审批卡片）
    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["pending_approval"] == events[-1]["requests"]

    # 批准 → 恢复执行
    with client.stream("POST", f"/api/sessions/{thread_id}/approval", json={"approved": True}) as response:
        resume_events = _parse_sse("".join(response.iter_text()))
    assert resume_events[0]["type"] == "tool_result"
    assert resume_events[-1]["type"] == "done"
    assert not build.exists()

    # 执行完毕后再审批 → 409
    assert client.post(f"/api/sessions/{thread_id}/approval", json={"approved": True}).status_code == 409


def test_approval_reject(tmp_path: Path) -> None:
    build = _user_root(tmp_path) / "build"
    build.mkdir(parents=True)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "rmdir /s /q build"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="好的，已保留目录。", id="a1"),
        ]
    )
    client = _client(tmp_path, model)
    thread_id = _new_thread(client)

    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "删掉 build 目录"}) as response:
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "approval_required"

    with client.stream("POST", f"/api/sessions/{thread_id}/approval", json={"approved": False}) as response:
        resume_events = _parse_sse("".join(response.iter_text()))
    result = resume_events[0]
    assert result["type"] == "tool_result" and result["is_error"] is True
    assert build.exists(), "拒绝后目录必须还在"


# ------------------------------------------------------------------ Trace / Trajectory
def test_trace_records_turn_and_is_visible_via_api(tmp_path: Path) -> None:
    (_user_root(tmp_path) / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "file_view", "args": {"path": "app.py"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="文件内容是 VALUE = 1。", id="a1"),
        ]
    )
    client = _client(tmp_path, model, trace_enabled=True)
    thread_id = _new_thread(client)

    with client.stream(
        "POST",
        "/api/chat",
        json={"thread_id": thread_id, "prompt": "看看 app.py", "trace": True},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "done"

    page = client.get(f"/api/sessions/{thread_id}/trace").json()
    assert page["capture"]["enabled"] is True
    kinds = {record["kind"] for record in page["records"]}
    assert {"user", "system", "message", "tool"} <= kinds
    assert page["turns"][0]["status"] == "done"

    message = next(record for record in page["records"] if record["kind"] == "message")
    detail = client.get(
        f"/api/sessions/{thread_id}/trace/records/{message['record_id']}"
    ).json()
    assert any(part["part"] == "request" for part in detail["parts"])
    request_part = client.get(
        f"/api/sessions/{thread_id}/trace/records/{message['record_id']}/parts/request"
    ).json()
    assert "看看 app.py" in request_part["content"]

    search = client.get(f"/api/sessions/{thread_id}/trace/search?q=VALUE").json()
    assert search["record_ids"]

    client.delete(f"/api/sessions/{thread_id}")
    assert client.get(f"/api/sessions/{thread_id}/trace").status_code == 404


def test_trace_approval_resume_keeps_single_turn(tmp_path: Path) -> None:
    build = _user_root(tmp_path) / "build"
    build.mkdir(parents=True)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "rmdir /s /q build"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已删除 build 目录", id="a1"),
        ]
    )
    client = _client(tmp_path, model, trace_enabled=True)
    thread_id = _new_thread(client)

    with client.stream(
        "POST",
        "/api/chat",
        json={"thread_id": thread_id, "prompt": "删掉 build 目录", "trace": True},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "approval_required"

    waiting_page = client.get(f"/api/sessions/{thread_id}/trace").json()
    assert [turn["turn_id"] for turn in waiting_page["turns"]] == ["t1"]
    assert waiting_page["turns"][0]["status"] == "waiting"

    with client.stream(
        "POST",
        f"/api/sessions/{thread_id}/approval",
        json={"approved": True, "trace": True},
    ) as response:
        assert response.status_code == 200
        resume_events = _parse_sse("".join(response.iter_text()))
    assert resume_events[-1]["type"] == "done"

    page = client.get(f"/api/sessions/{thread_id}/trace").json()
    assert [turn["turn_id"] for turn in page["turns"]] == ["t1"]
    assert page["turns"][0]["status"] == "done"
    assert page["running"] is False
    steps = {
        record["step_index"]
        for record in page["records"]
        if record["kind"] == "message" and record["step_index"] is not None
    }
    assert {1, 2} <= steps


def test_trace_disabled_leaves_no_traces_db(tmp_path: Path) -> None:
    model = ScriptedChatModel(script=[AIMessage(content="ok")])
    client = _client(tmp_path, model)
    thread_id = _new_thread(client)

    with client.stream(
        "POST",
        "/api/chat",
        json={"thread_id": thread_id, "prompt": "你好", "trace": True},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "done"

    page = client.get(f"/api/sessions/{thread_id}/trace").json()
    assert page["capture"]["enabled"] is False
    assert page["records"] == []

    client.delete(f"/api/sessions/{thread_id}")
    assert not (tmp_path / "state" / "local" / "traces.db").exists()

