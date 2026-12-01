"""Web 服务端斜杠命令测试：清单接口、SSE 事件、注入、历史还原、开关关闭。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.config import Settings
from fiagent.orchestration.runtime import build_checkpointer
from fiagent.skills.registry import SKILL_BLOCK_START
from server.app import create_app
from tests.support import ChunkedChatModel, api_client


def _settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
        **overrides,
    )


def _write_package(
    root: Path,
    name: str,
    *,
    description: str,
    instruction: str,
    argument_hint: str = "",
) -> Path:
    """写一个最小可解析的目录包；Skill 只能从这里进注册表。"""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    hint_line = f"\nargument_hint: {argument_hint}" if argument_hint else ""
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}{hint_line}\n---\n\n{instruction}\n",
        encoding="utf-8",
    )
    return directory


def _write_review_package(tmp_path: Path) -> Settings:
    """带 review / explain / test / plan 四个目录包的配置（名称沿用历史用例）。"""
    root = tmp_path / "skills"
    _write_package(
        root,
        "review",
        description="审查代码，按严重程度列出问题与依据",
        instruction="任务：代码审查。先查看目标文件，审查范围是 {arguments}。只读，不改动文件。",
        argument_hint="<文件或目录>",
    )
    _write_package(
        root,
        "explain",
        description="解释代码的结构与调用关系",
        instruction="任务：解释 {arguments} 的实现。结论附文件与行号。",
    )
    _write_package(
        root,
        "test",
        description="运行测试并整理结果",
        instruction="任务：运行测试并总结结果，目标是 {arguments}。",
    )
    _write_package(
        root,
        "plan",
        description="产出只读的实施计划",
        instruction="任务：为需求 {arguments} 制定实施计划。",
    )
    return _settings(tmp_path, skill_packages_root=str(root))


def _client(tmp_path: Path, settings: Settings, model: ChunkedChatModel | None = None) -> TestClient:
    from fiagent.orchestration.factory import build_agent

    fake = model or ChunkedChatModel(script=[AIMessage(content="完成")])
    checkpointer = build_checkpointer(settings)
    agent = build_agent(settings, model=fake, checkpointer=checkpointer)
    return api_client(create_app(settings, checkpointer, agent=agent))


def _parse_sse(text: str) -> list[dict]:
    return [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


def _new_thread(client: TestClient) -> str:
    """会话标识只能由服务端生成：先建会话再提问。"""
    return str(client.post("/api/sessions").json()["id"])


def _chat(client: TestClient, prompt: str, thread_id: str) -> list[dict]:
    with client.stream(
        "POST", "/api/chat", json={"thread_id": thread_id, "prompt": prompt}
    ) as response:
        assert response.status_code == 200
        return _parse_sse("".join(response.iter_text()))


def test_skills_endpoint(tmp_path: Path) -> None:
    settings = _write_review_package(tmp_path)
    client = _client(tmp_path, settings)
    data = client.get("/api/skills").json()

    assert data["enabled"] is True
    assert [item["name"] for item in data["skills"]] == ["explain", "plan", "review", "test"]
    review = next(item for item in data["skills"] if item["name"] == "review")
    assert review["usage"] == "/review <文件或目录>"

    disabled = _client(tmp_path, settings.model_copy(update={"skill_enabled": False}))
    assert disabled.get("/api/skills").json()["enabled"] is False


def test_chat_skill_event_injection_and_history(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[AIMessage(content="审查完成")])
    client = _client(tmp_path, _write_review_package(tmp_path), model)

    events = _chat(client, "/review fiagent/graph.py", _new_thread(client))
    assert events[0]["type"] == "skill"
    assert events[0]["name"] == "review"
    assert events[0]["arguments"] == "fiagent/graph.py"
    assert events[-1]["type"] == "done" and events[-1]["content"] == "审查完成"

    # 模型实际看到的用户消息含 Skill 指令；会话标题用原始输入
    last_user = [m for m in model.seen_messages[0] if getattr(m, "type", "") == "human"][-1]
    assert last_user.content.startswith(SKILL_BLOCK_START.format(name="review"))
    assert "代码审查" in last_user.content
    title = client.get("/api/sessions").json()[0]["title"]
    assert title.startswith("/review")

    # 历史恢复只返回用户的原始斜杠命令，不把注入块展示给前端
    thread_id = client.get("/api/sessions").json()[0]["id"]
    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["messages"][0]["role"] == "user"
    assert history["messages"][0]["content"] == "/review fiagent/graph.py"


def test_help_and_unknown_commands_do_not_call_model(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[AIMessage(content="不该被调用")])
    client = _client(tmp_path, _write_review_package(tmp_path), model)

    help_events = _chat(client, "/help", _new_thread(client))
    assert [event["type"] for event in help_events] == ["skill_list"]
    assert "review" in [item["name"] for item in help_events[0]["skills"]]

    unknown_events = _chat(client, "/ghost x", _new_thread(client))
    assert len(unknown_events) == 1 and unknown_events[0]["type"] == "error"
    assert "未知 Skill" in unknown_events[0]["message"]

    # 两种命令都不启动 Agent
    assert model.seen_messages == []


def test_disabled_setting_treats_slash_as_plain_prompt(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[AIMessage(content="普通回答")])
    settings = _write_review_package(tmp_path).model_copy(update={"skill_enabled": False})
    client = _client(tmp_path, settings, model)

    thread_id = _new_thread(client)
    events = _chat(client, "/review app.py", thread_id)
    assert "skill" not in [event["type"] for event in events]
    assert events[-1]["type"] == "done"

    last_user = [m for m in model.seen_messages[0] if getattr(m, "type", "") == "human"][-1]
    assert last_user.content == "/review app.py"
    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["messages"][0]["content"] == "/review app.py"


def test_skill_card_precedes_agent_events(tmp_path: Path) -> None:
    model = ChunkedChatModel(script=[AIMessage(content="完成")])
    settings = _write_review_package(tmp_path)
    client = _client(tmp_path, settings, model)

    thread_id = _new_thread(client)
    events = _chat(client, "/plan 增加新能力", thread_id)
    assert events[0]["type"] == "skill" and events[0]["name"] == "plan"
    assert events[-1]["type"] == "done"
    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["messages"][0]["content"] == "/plan 增加新能力"
