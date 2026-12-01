"""压缩与轮次入口的接线测试：事件下发、overflow 补救、/compact 命令。

用假图（只需 ``stream`` / ``get_state`` / ``update_state``）驱动，不联网、不建图。
"""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk

from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext
from server.compact_events import compact_events as _compact_events
from server.runner import iter_agent_events, sanitize_events
from tests.support import ScriptedChatModel, api_client
from tests.compaction.test_compaction_service import SUMMARY, _history
from tests.server.test_server_api import _new_thread, _parse_sse


class FakeAgent:
    """最小图替身：可指定前 N 次 stream 抛"输入过长"。"""

    def __init__(self, messages, *, overflow_times: int = 0) -> None:
        self.messages = list(messages)
        self.overflow_times = overflow_times
        self.updates: list[dict] = []
        self.stream_calls = 0

    def get_state(self, _config):
        return SimpleNamespace(values={"messages": list(self.messages)}, tasks=[])

    def update_state(self, _config, update):
        self.updates.append(update)
        self.messages.extend(update.get("messages") or [])

    def stream(self, *_args, **_kwargs):
        self.stream_calls += 1
        if self.overflow_times > 0:
            self.overflow_times -= 1
            raise RuntimeError(
                "Error code: 400 - This model's maximum context length is 128000 tokens."
            )
        self.messages.append(AIMessage(content="完成"))
        yield (AIMessageChunk(content="完成"), {})


def _settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        compaction_context_window_tokens=200_000,
        compaction_keep_tokens=1_000,
    )


def _context(settings: Settings, model) -> RuntimeContext:
    return RuntimeContext(
        settings=settings,
        thread_id="thread-compact",
        model=model,
        model_id="openai:gpt-4o-mini",
    )


# --------------------------------------------------------------------- 自动压缩事件
def test_auto_compaction_emits_event_before_answer(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history())
    events = list(
        iter_agent_events(
            agent, _context(settings, model), {}, {"messages": [{"role": "user", "content": "继续"}]}
        )
    )
    assert events[0]["type"] == "compaction"
    assert events[0]["status"] == "compacted"
    assert events[0]["trigger"] == "auto"
    assert events[0]["summary"].startswith("## Objective")
    assert any(event["type"] == "done" for event in events)
    assert len(agent.updates) == 1


def test_compaction_event_summary_is_path_sanitized(tmp_path) -> None:
    """摘要正文由模型生成，可能复述历史里的物理路径：出口必须同样清洗。"""
    settings = _settings(tmp_path)
    leak = tmp_path / "workspace" / "note.txt"
    model = ScriptedChatModel(
        script=[AIMessage(content=SUMMARY.replace("- (none)", f"- {leak}", 1))]
    )
    agent = FakeAgent(_history())
    events = list(
        iter_agent_events(
            agent, _context(settings, model), {}, {"messages": [{"role": "user", "content": "继续"}]}
        )
    )
    assert events[0]["type"] == "compaction"
    assert str(leak) not in events[0]["summary"]
    assert "note.txt" in events[0]["summary"]


def test_compaction_event_is_absent_when_below_threshold(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history(usage=1_000))
    events = list(
        iter_agent_events(agent, _context(settings, model), {}, {"messages": [{"role": "user", "content": "继续"}]})
    )
    assert all(event["type"] != "compaction" for event in events)
    assert agent.updates == []


# --------------------------------------------------------------------- overflow 补救
def test_overflow_rescue_compacts_once_and_retries(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history(usage=None), overflow_times=1)
    events = list(
        iter_agent_events(agent, _context(settings, model), {}, {"messages": [{"role": "user", "content": "继续"}]})
    )
    kinds = [event["type"] for event in events]
    # 补救后重跑的那一轮会正常产出 step / token；关键是首个事件为 compaction
    assert kinds[0] == "compaction" and kinds[-1] == "done"
    assert kinds.count("compaction") == 1
    assert events[0]["trigger"] == "overflow"
    assert agent.stream_calls == 2
    assert len(agent.updates) == 1


def test_overflow_rescue_happens_only_once(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history(usage=None), overflow_times=2)
    events = list(
        iter_agent_events(agent, _context(settings, model), {}, {"messages": [{"role": "user", "content": "继续"}]})
    )
    kinds = [event["type"] for event in events]
    assert kinds[0] == "compaction" and kinds[-1] == "error"
    assert kinds.count("compaction") == 1
    assert agent.stream_calls == 2
    assert len(agent.updates) == 1


def test_resume_input_does_not_trigger_overflow_rescue(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history(usage=None), overflow_times=1)
    events = list(iter_agent_events(agent, _context(settings, model), {}, ResumeInput()))
    assert [event["type"] for event in events] == ["error"]
    assert agent.updates == []


class ResumeInput:
    """``Command(resume=...)`` 的替身：非 dict 即视为恢复输入。"""

    def __repr__(self) -> str:  # pragma: no cover - 仅用于排障输出
        return "Command(resume=...)"


# --------------------------------------------------------------------- /compact
class _WriteFailingAgent(FakeAgent):
    """压缩 checkpoint 落盘失败的替身：异常文本带一个工作区内的物理路径。"""

    def __init__(self, messages, leak_path) -> None:
        super().__init__(messages)
        self._leak_path = leak_path

    def update_state(self, _config, _update) -> None:
        raise OSError(f"cannot write checkpoint: {self._leak_path}")


def test_compact_events_compacts_and_reports(tmp_path) -> None:
    """模型实例与压缩专用模型都取自上下文，``_compact_events`` 不接触注册表。"""
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent(_history())
    context = _context(settings, model)
    events = list(
        _compact_events(
            settings,
            agent=agent,
            context=context,
            config={"configurable": context.configurable()},
        )
    )
    assert events[0]["type"] == "compaction" and events[0]["trigger"] == "manual"
    assert events[1]["type"] == "done"
    assert len(agent.updates) == 1


def test_compact_events_explains_skip(tmp_path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    agent = FakeAgent([])
    context = _context(settings, model)
    events = list(
        _compact_events(
            settings,
            agent=agent,
            context=context,
            config={"configurable": context.configurable()},
        )
    )
    assert events[0]["status"] == "skipped"
    assert events[1]["content"] == "当前会话还没有历史，无需压缩。"


def test_compact_events_are_path_sanitized(tmp_path) -> None:
    """/compact 的失败信息经 sanitize_events 清洗：物理路径不得原样下发。

    自动压缩事件走 ``iter_agent_events`` 有这层保护；``/compact`` 是旁路事件源，
    必须在装配点包上同一套清洗，否则写盘失败的 OSError 文本会泄漏服务器路径。
    """
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content=SUMMARY)])
    leak = tmp_path / "checkpoints.sqlite"
    agent = _WriteFailingAgent(_history(), leak)
    context = _context(settings, model)
    raw = _compact_events(
        settings, agent=agent, context=context, config={"configurable": context.configurable()}
    )
    events = list(sanitize_events(raw, context))

    assert events[0]["status"] == "failed"
    for event in events:
        assert str(leak) not in str(event.get("message") or "")
    assert "checkpoints.sqlite" in events[1]["message"]


def test_chat_routes_compact_command_without_starting_agent(tmp_path, monkeypatch) -> None:
    """``/compact`` 由协议层直接展开，不进入 Agent（不产生模型回答）。"""
    from fiagent.orchestration.factory import build_agent
    from fiagent.orchestration.runtime import build_checkpointer
    from server.app import create_app
    from tests.server.test_server_api import _settings as api_settings

    calls: list[dict] = []

    def fake_compact_events(*_args, **_kwargs):
        calls.append(_kwargs)
        yield {"type": "compaction", "status": "compacted", "trigger": "manual", "reason": "ok"}
        yield {"type": "done", "content": "上下文已压缩"}

    monkeypatch.setattr("server.routers.chat._compact_events", fake_compact_events)

    settings = api_settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="不该被调用")])
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    client = api_client(create_app(settings, build_checkpointer(settings), agent=agent))

    thread = _new_thread(client)
    response = client.post("/api/chat", json={"thread_id": thread, "prompt": "/compact"})
    events = _parse_sse(response.text)

    assert [event["type"] for event in events] == ["compaction", "done"]
    assert calls, "必须走压缩分支"
    assert model.seen_messages == []
