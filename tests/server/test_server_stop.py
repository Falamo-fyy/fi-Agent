"""中断接口与后台命令接口（server.app）的集成测试。

覆盖：无运行时的停止是幂等的空操作 / 后台命令列表 / 主动结束 /
删除会话连带结束后台命令。真实"运行中停止"由 ``tests/test_cancellation.py``
的端到端用例覆盖（那里能直接控制取消时机）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.processes import registry
from fiagent.orchestration.runtime import build_checkpointer
from server import runner
from server.app import create_app
from tests.support import ScriptedChatModel, api_client

DANGEROUS = "rmdir /s /q build"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
        web_sessions_path=tmp_path / "sessions.json",
        web_frontend_dist=tmp_path / "no-dist",
        agent_state_root=tmp_path / "state",
    )


def _client(tmp_path: Path) -> TestClient:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="ok", id="a1")])
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    return api_client(create_app(settings, build_checkpointer(settings), agent=agent))


def _new_thread(client: TestClient) -> str:
    return str(client.post("/api/sessions").json()["id"])


def _python(code: str) -> str:
    return f'"{sys.executable}" -c "{code}"'


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_stop_without_active_run_is_noop(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        thread_id = _new_thread(client)

        response = client.post(f"/api/sessions/{thread_id}/stop")

        assert response.status_code == 200
        assert response.json() == {"cancelled": False, "finished": True}


def test_stop_unknown_session_returns_404(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.post("/api/sessions/not-a-thread/stop").status_code == 404


def test_background_processes_can_be_listed_and_stopped(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        thread_id = _new_thread(client)
        record = registry.start(
            thread_id,
            _python("import time; time.sleep(60)"),
            cwd=tmp_path,
            log_dir=tmp_path / "logs",
        )
        try:
            listed = client.get(f"/api/sessions/{thread_id}/processes").json()
            assert [item["pid"] for item in listed] == [record.pid]
            assert listed[0]["running"] is True
            assert "time.sleep(60)" in listed[0]["command"]
            # 日志路径按工作区相对化 / 退化到文件名，绝不返回物理绝对路径
            assert not Path(listed[0]["log"]).is_absolute()
            assert listed[0]["log"].endswith(".log")

            stopped = client.post(f"/api/sessions/{thread_id}/processes/{record.pid}/stop")
            assert stopped.status_code == 200
            assert stopped.json() == {"stopped": True, "pid": record.pid}
            assert _wait_until(lambda: record.running is False)

            again = client.post(f"/api/sessions/{thread_id}/processes/{record.pid}/stop")
            assert again.status_code == 404
        finally:
            registry.stop_thread(thread_id)


def test_delete_session_stops_its_background_processes(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        thread_id = _new_thread(client)
        record = registry.start(
            thread_id,
            _python("import time; time.sleep(60)"),
            cwd=tmp_path,
            log_dir=tmp_path / "logs",
        )
        try:
            assert client.delete(f"/api/sessions/{thread_id}").status_code == 200
            assert _wait_until(lambda: record.running is False)
            assert registry.list(thread_id) == []
        finally:
            registry.stop_thread(thread_id)


def test_stopped_background_process_is_known_to_next_turn(tmp_path: Path) -> None:
    """结束后台命令 → 下一轮对话的 checkpoint 里有通知，模型才能感知。

    直接在停止接口里写 checkpoint 会与可能正在运行的轮次并发（分叉），
    所以实现是"缓存 + 下一轮启动前注入"，本用例同时验证两段。
    """
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="ok", id="a1")])
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    with api_client(create_app(settings, build_checkpointer(settings), agent=agent)) as client:
        thread_id = _new_thread(client)
        record = registry.start(
            thread_id,
            _python("import time; time.sleep(60)"),
            cwd=tmp_path,
            log_dir=tmp_path / "logs",
        )
        try:
            stopped = client.post(f"/api/sessions/{thread_id}/processes/{record.pid}/stop")
            assert stopped.status_code == 200
            assert _wait_until(lambda: record.running is False)

            # 通知还没进 checkpoint：它缓存在进程内，等下一轮对话注入
            before = agent.get_state({"configurable": {"thread_id": thread_id}})
            assert not (getattr(before, "values", None) or {}).get("messages")

            chat = client.post("/api/chat", json={"thread_id": thread_id, "prompt": "你好"})
            assert chat.status_code == 200

            messages = agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
            assert "[后台命令已结束]" in runner.text_of(messages[0]), messages
            assert str(record.pid) in runner.text_of(messages[0])
            assert [message.type for message in messages[:2]] == ["ai", "human"], (
                "通知必须在下一轮的用户消息之前，模型才知道命令是在提问前被结束的"
            )
        finally:
            registry.stop_thread(thread_id)


def test_failed_background_stop_pushes_no_notice(tmp_path: Path) -> None:
    """结束失败（pid 不存在）不能留通知：模型不该被告知一件没发生的事。"""
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="ok", id="a1")])
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    with api_client(create_app(settings, build_checkpointer(settings), agent=agent)) as client:
        thread_id = _new_thread(client)
        assert client.post(f"/api/sessions/{thread_id}/processes/999999/stop").status_code == 404

        chat = client.post("/api/chat", json={"thread_id": thread_id, "prompt": "你好"})
        assert chat.status_code == 200

        messages = agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
        assert not any("[后台命令已结束]" in runner.text_of(message) for message in messages)


def test_notice_is_skipped_while_approval_pending(tmp_path: Path) -> None:
    """审批挂起时不得往 checkpoint 追加说明：实测会清空 interrupt，批准被静默丢弃。

    这是 ``append_notes`` 的保护分支：返回 ``False`` 表示没写入，调用方据此
    保留通知等下一次安全时机，而不是把一条会破坏挂起态的消息硬写进去。
    """
    (tmp_path / "build").mkdir()
    settings = _settings(tmp_path)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "shell",
                        "args": {"command": DANGEROUS},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    config = {"configurable": {"thread_id": "t-pending"}}

    result = agent.invoke({"messages": [{"role": "user", "content": "删掉 build 目录"}]}, config=config)
    assert result.get("__interrupt__"), "危险命令必须先挂起审批"
    assert [item["name"] for item in runner.pending_approval_requests(agent, config)] == ["shell"]

    written = runner.append_notes(agent, config, ["[后台命令已结束] 探针"])

    assert written is False
    assert runner.pending_approval_requests(agent, config), "挂起态写入会清空 interrupt 载荷"
    contents = [runner.text_of(message) for message in agent.get_state(config).values["messages"]]
    assert not any("探针" in item for item in contents)

    # 反向确认保护分支确有作用：绕过保护直接写，挂起审批随即消失。
    # 该断言同时记录上游行为——若 langgraph 改变语义，这里会失败并提示重新评估。
    assert runner.append_notes(agent, config, ["[后台命令已结束] 探针"], skip_when_interrupted=False) is True
    assert runner.pending_approval_requests(agent, config) == []
