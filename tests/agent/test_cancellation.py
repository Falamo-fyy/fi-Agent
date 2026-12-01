"""用户中断与进程回收的单测：信号、前台强杀、后台注册表、图级收尾。

对应三条真实故障路径：

1. 用户点停止后 Agent 仍在跑 → 模型节点必须协作式退出（``TurnCancelled``）；
2. 前台命令在跑时停止 → 必须强杀**整棵进程树**，不能留下孤儿进程；
3. 后台命令脱离本轮事件流 → 必须能按会话找到并主动结束。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.session.cancellation import TurnCancelled, TurnCancellation
from fiagent.config import Settings
from fiagent.processes import BackgroundRegistry, kill_process_tree
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from fiagent.tools.shell import CANCELLED_EXIT_CODE, run_command
from server import runner
from tests.support import ChunkedChatModel, ScriptedChatModel, TrickleChatModel


def _python(code: str) -> str:
    """构造一条跨平台的 python 命令。"""
    return f'"{sys.executable}" -c "{code}"'


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    """轮询等待条件成立（Windows 上 taskkill 返回后进程状态可能滞后一拍）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------------ 信号本身


def test_cancel_sets_flag_and_runs_killers() -> None:
    cancellation = TurnCancellation()
    calls: list[str] = []
    cancellation.register(lambda: calls.append("kill"))
    assert cancellation.cancelled is False

    cancellation.cancel()

    assert cancellation.cancelled is True
    assert calls == ["kill"]
    with pytest.raises(TurnCancelled):
        cancellation.raise_if_cancelled()


def test_register_after_cancel_runs_immediately() -> None:
    """取消发生在注册之前时，资源仍要被回收（否则子进程无人回收）。"""
    cancellation = TurnCancellation()
    cancellation.cancel()
    calls: list[str] = []

    token = cancellation.register(lambda: calls.append("kill"))

    assert token == -1
    assert calls == ["kill"]


def test_revoked_killer_is_not_called() -> None:
    cancellation = TurnCancellation()
    calls: list[str] = []
    token = cancellation.register(lambda: calls.append("kill"))

    cancellation.revoke(token)
    cancellation.cancel()

    assert calls == []


def test_cancel_is_idempotent() -> None:
    cancellation = TurnCancellation()
    calls: list[str] = []
    cancellation.register(lambda: calls.append("kill"))

    cancellation.cancel()
    cancellation.cancel()

    assert calls == ["kill"]


def test_cancellation_stops_model_call_in_graph() -> None:
    """已取消时 ``call_model`` 不发起模型调用，由 ``error_handler`` 直接收尾。"""
    from fiagent.orchestration.graph import build_graph

    cancelled = TurnCancellation()
    cancelled.cancel()
    settings = Settings(_env_file=None, checkpointer_type="none")
    model = ScriptedChatModel(script=[AIMessage(content="不该出现")])
    graph = build_graph(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-cancel", cancellation=cancelled)

    graph.invoke(
        {"messages": [{"role": "user", "content": "hi"}]},
        config={"configurable": {"thread_id": "t-cancel"}},
        context=context,
    )
    assert model.seen_messages == [], "中断后不应再发起模型调用"


def test_cancelled_tool_message_keeps_pairing() -> None:
    """中断后剩余工具不执行，但仍写回配对的 ToolMessage（避免悬空 tool_call）。"""
    from langchain.tools import ToolRuntime
    from langgraph.prebuilt.tool_node import ToolCallRequest

    from fiagent.orchestration.tool_wrappers import CANCELLED_TOOL_TEXT, cancelled_tool_message
    from fiagent.tools import shell

    def _request(cancellation: TurnCancellation) -> ToolCallRequest:
        context = RuntimeContext(settings=Settings(_env_file=None), cancellation=cancellation)
        runtime = ToolRuntime(
            state={},
            context=context,
            config={"configurable": {"thread_id": "t"}},
            stream_writer=lambda *_: None,
            tool_call_id="call-1",
            store=None,
            tools=[shell],
        )
        return ToolCallRequest(
            tool_call={"name": "shell", "args": {"command": "echo hi"}, "id": "call-1", "type": "tool_call"},
            tool=shell,
            state={},
            runtime=runtime,
        )

    assert cancelled_tool_message(_request(TurnCancellation())) is None

    cancelled = TurnCancellation()
    cancelled.cancel()
    message = cancelled_tool_message(_request(cancelled))
    assert message is not None
    assert message.tool_call_id == "call-1"
    assert message.content == CANCELLED_TOOL_TEXT


# ------------------------------------------------------------------ 前台命令


def test_pre_cancelled_command_is_terminated_immediately(tmp_path: Path) -> None:
    cancellation = TurnCancellation()
    cancellation.cancel()

    started = time.monotonic()
    result = run_command(
        _python("import time; time.sleep(30)"),
        cwd=tmp_path,
        timeout=60.0,
        max_output_chars=1000,
        cancellation=cancellation,
    )

    assert result.cancelled is True
    assert result.ok is False
    assert result.exit_code == CANCELLED_EXIT_CODE
    assert time.monotonic() - started < 15


def test_running_command_is_killed_on_cancel(tmp_path: Path) -> None:
    """运行中取消：不等超时，并返回"已中断"而不是失败。"""
    cancellation = TurnCancellation()
    timer = threading.Timer(0.5, cancellation.cancel)
    timer.start()
    started = time.monotonic()
    try:
        result = run_command(
            _python("import time; time.sleep(30)"),
            cwd=tmp_path,
            timeout=60.0,
            max_output_chars=1000,
            cancellation=cancellation,
        )
    finally:
        timer.cancel()

    assert result.cancelled is True
    assert time.monotonic() - started < 15


def test_kill_process_tree_is_idempotent(tmp_path: Path) -> None:
    import subprocess

    process = subprocess.Popen(
        _python("import time; time.sleep(30)"),
        shell=True,
        cwd=str(tmp_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    kill_process_tree(process)
    kill_process_tree(process)
    assert _wait_until(lambda: process.poll() is not None)


# ------------------------------------------------------------------ 后台命令


def test_background_process_registry(tmp_path: Path) -> None:
    registry = BackgroundRegistry()
    record = registry.start(
        "t-bg",
        _python("import time; time.sleep(60)"),
        cwd=tmp_path,
        log_dir=tmp_path / "logs",
    )
    try:
        assert record.running is True
        assert [item.pid for item in registry.list("t-bg")] == [record.pid]
        assert registry.list("t-other") == []
        assert record.log_path.exists()
        assert registry.list("t-bg")[0].public()["running"] is True
    finally:
        assert registry.stop("t-bg", record.pid) is not None
    assert _wait_until(lambda: record.running is False)
    assert registry.stop("t-bg", record.pid) is None
    assert registry.list("t-bg") == []


def test_stop_thread_and_stop_all(tmp_path: Path) -> None:
    registry = BackgroundRegistry()
    first = registry.start("t1", _python("import time; time.sleep(60)"), cwd=tmp_path, log_dir=tmp_path)
    second = registry.start("t1", _python("import time; time.sleep(60)"), cwd=tmp_path, log_dir=tmp_path)
    third = registry.start("t2", _python("import time; time.sleep(60)"), cwd=tmp_path, log_dir=tmp_path)
    try:
        assert registry.stop_thread("t1") == 2
        assert _wait_until(lambda: not first.running and not second.running)
        assert third.running is True
    finally:
        assert registry.stop_all() == 1
    assert _wait_until(lambda: third.running is False)


# ------------------------------------------------------------------ 共享状态


def test_run_registry_serializes_cancels_and_waits() -> None:
    """同一会话只允许一轮；停止接口靠它找到中断信号并等待收尾。"""
    from server.runs import ConcurrentTurn, RunRegistry

    runs = RunRegistry()
    run = runs.begin("t-serial")
    other = runs.begin("t-other")
    try:
        with pytest.raises(ConcurrentTurn):
            runs.begin("t-serial")
        assert runs.current("t-serial") is run
        assert runs.cancel("t-serial") is True
        assert run.cancellation.cancelled is True
        assert runs.cancel("t-missing") is False
        assert runs.wait("t-serial", 0.01) is False
    finally:
        runs.finish(run)
        runs.finish(other)
    assert runs.current("t-serial") is None
    assert runs.wait("t-serial", 0.01) is True
    runs.finish(run)


# ------------------------------------------------------------------ 预算与取消


def test_turn_budget_limit_cancels_and_closes_stream() -> None:
    """超时 / 超 token 与用户停止共用同一中断信号，且必须关闭内层事件流。"""
    from server.limits import TurnBudget, enforce_turn_budget

    closed: list[bool] = []

    def events():
        try:
            yield {"type": "token", "content": "a"}
            yield {"type": "token", "content": "bb"}
            yield {"type": "done", "content": ""}
        finally:
            closed.append(True)

    cancellation = TurnCancellation()
    budget = TurnBudget(timeout_seconds=100, max_tokens=1, chars_per_token=1.0)

    output = list(enforce_turn_budget(events(), budget, on_limit=cancellation.cancel))

    assert output[-1]["type"] == "error"
    assert output[-1]["code"] == "token_budget_exceeded"
    assert cancellation.cancelled is True
    assert closed == [True], "内层事件流必须先关闭，Agent 才不会继续在后台跑"


# ------------------------------------------------------------------ 事件流与图


def _settings(tmp_path: Path, **overrides) -> Settings:
    overrides.setdefault("checkpointer_type", "memory")
    overrides.setdefault("checkpointer_type", "memory")
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        **overrides,
    )


def _agent(settings: Settings, model):
    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def test_runner_reports_aborted_before_calling_model(tmp_path: Path) -> None:
    """已取消的轮次不发起模型调用，只回一条 ``aborted``（不是 ``error``）。"""
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="不应被调用", id="a1")])
    agent = _agent(settings, model)
    cancellation = TurnCancellation()
    cancellation.cancel()
    context = RuntimeContext(settings=settings, thread_id="t-aborted", cancellation=cancellation)

    events = list(
        runner.iter_agent_events(
            agent,
            context,
            {"configurable": context.configurable()},
            {"messages": [{"role": "user", "content": "你好"}]},
        )
    )

    assert events == [{"type": "aborted", "message": "本轮已被用户中断"}]
    assert model.seen_messages == []
    snapshot = agent.get_state({"configurable": context.configurable()})
    assert not (getattr(snapshot, "values", None) or {}).get("messages"), (
        "还没开始就被取消的轮次不写任何消息，也不落中断标记（用户消息都没进 checkpoint）"
    )


def test_graph_cancellation_writes_no_recover_message(tmp_path: Path) -> None:
    """图内取消走 ``recover``，但不写 ``[recover]`` 消息：这是正常停止，不是失败。"""
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="不应被调用", id="a1")])
    agent = _agent(settings, model)
    cancellation = TurnCancellation()
    cancellation.cancel()
    context = RuntimeContext(settings=settings, thread_id="t-graph", cancellation=cancellation)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "你好"}]},
        config={"configurable": context.configurable()},
        context=context,
    )

    assert model.seen_messages == []
    assert not any("[recover]" in runner.text_of(message) for message in result["messages"])


def test_stop_during_shell_command_kills_it_and_ends_with_aborted(tmp_path: Path) -> None:
    """端到端：命令执行中取消 → 子进程被杀、不再调模型、流以 ``aborted`` 结束。

    同时校验 checkpoint 里那条 ``tool_call`` 有对应的 ``ToolMessage``：否则下一轮
    请求会被模型 API 以 400 拒绝（历史悬空工具调用）。
    """
    settings = _settings(tmp_path)
    model = ChunkedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "shell",
                        "args": {"command": _python("import time; time.sleep(60)")},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
                id="a1",
            ),
            AIMessage(content="不应被调用", id="a2"),
        ]
    )
    agent = _agent(settings, model)
    cancellation = TurnCancellation()
    context = RuntimeContext(settings=settings, thread_id="t-shell", cancellation=cancellation)
    config = {"configurable": context.configurable()}

    timer = threading.Timer(1.0, cancellation.cancel)
    timer.start()
    started = time.monotonic()
    try:
        events = list(
            runner.iter_agent_events(
                agent, context, config, {"messages": [{"role": "user", "content": "跑一下"}]}
            )
        )
    finally:
        timer.cancel()

    kinds = [event["type"] for event in events]
    assert "aborted" in kinds, kinds
    assert "error" not in kinds, kinds
    assert time.monotonic() - started < 30
    assert len(model.seen_messages) == 1, "取消后不应再发起模型调用"

    state = agent.get_state(config)
    messages = state.values["messages"]
    # 末尾是中断标记（下一轮模型据此知道这一轮没有结果、不要重试），
    # shell 的 ToolMessage 仍保留在历史里，配对关系不受标记影响。
    assert runner.INTERRUPTED_TURN_NOTE in runner.text_of(messages[-1])
    assert any("[shell] 已被用户中断" in runner.text_of(message) for message in messages)
    call_ids = {
        call["id"]
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
    }
    result_ids = {
        getattr(message, "tool_call_id", "") for message in messages if message.type == "tool"
    }
    assert call_ids == result_ids, "工具调用与结果必须成对，否则下一轮会被 API 拒绝"


def test_stop_during_model_stream_persists_interrupted_note(tmp_path: Path) -> None:
    """取消落在模型流式中：checkpoint 只剩用户裸请求，必须补上中断标记。

    线上真实复现过的故障：停止时模型节点抛 ``TurnCancelled``，失败的 super-step
    不提交任何消息，历史里只有用户的裸请求；下一轮模型把"没有回复的请求"当成
    "还没执行的指令"，把刚被停掉的命令原样重跑了一遍。
    """
    settings = _settings(tmp_path)
    model = TrickleChatModel(
        script=[AIMessage(content="这是一段足够长的回答" * 15, id="a1")], chunk_delay=0.03
    )
    agent = _agent(settings, model)
    cancellation = TurnCancellation()
    context = RuntimeContext(settings=settings, thread_id="t-stream", cancellation=cancellation)
    config = {"configurable": context.configurable()}

    timer = threading.Timer(0.2, cancellation.cancel)
    timer.start()
    try:
        events = list(
            runner.iter_agent_events(
                agent, context, config, {"messages": [{"role": "user", "content": "介绍一下自己"}]}
            )
        )
    finally:
        timer.cancel()

    kinds = [event["type"] for event in events]
    assert "aborted" in kinds, kinds
    assert "error" not in kinds, kinds

    state = agent.get_state(config)
    messages = state.values["messages"]
    assert [message.type for message in messages] == ["human", "ai"], (
        "被取消的模型调用不能留下半成品消息，末尾必须是中断标记"
    )
    assert runner.INTERRUPTED_TURN_NOTE in runner.text_of(messages[-1])
