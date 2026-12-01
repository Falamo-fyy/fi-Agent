"""CLI 人工授权交互测试：批准 / 拒绝 / 输入中断 三种路径。"""

from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.main import (
    _invoke_with_approval,
    _pending_approval_requests,
    build_parser,
    resume_pending_approval,
)
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from tests.support import ScriptedChatModel

DANGEROUS = "rmdir /s /q build"


def _agent(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
    )
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": DANGEROUS}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-cli")
    config = {"configurable": context.configurable()}
    return agent, context, config


def _build_dir(tmp_path: Path) -> Path:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")
    return build


def test_cli_approve_executes_the_command(tmp_path: Path, monkeypatch) -> None:
    build = _build_dir(tmp_path)
    agent, context, config = _agent(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda *_: "y")

    _invoke_with_approval(agent, context, config, "删掉 build 目录")

    assert not build.exists()


def test_cli_reject_keeps_the_directory(tmp_path: Path, monkeypatch) -> None:
    build = _build_dir(tmp_path)
    agent, context, config = _agent(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda *_: "n")

    _invoke_with_approval(agent, context, config, "删掉 build 目录")

    assert build.exists()


def test_cli_interrupt_is_treated_as_reject(tmp_path: Path, monkeypatch) -> None:
    """Ctrl-C / EOF 不应放行危险操作。"""
    build = _build_dir(tmp_path)
    agent, context, config = _agent(tmp_path)

    def _raise(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", _raise)

    _invoke_with_approval(agent, context, config, "删掉 build 目录")

    assert build.exists()


def test_cli_no_approval_for_harmless_command(tmp_path: Path, monkeypatch) -> None:
    """普通命令不应打扰用户（没有 input 调用）。"""
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
    )
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": "echo hello"}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-cli-ok")

    def _boom(*_args):  # pragma: no cover - 有调用就说明打扰了用户
        raise AssertionError("普通命令不应请求授权")

    monkeypatch.setattr(builtins, "input", _boom)

    result = _invoke_with_approval(
        agent, context, {"configurable": context.configurable()}, "打个招呼"
    )
    assert result["messages"]


# ------------------------------------------------------- 跨进程恢复挂起审批
def _pending_setup(tmp_path: Path):
    """制造一个已落盘的审批中断，并用新 Agent 实例模拟进程重启后的装配。"""
    build = _build_dir(tmp_path)
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
    )
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": DANGEROUS}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )
    saver = InMemorySaver()
    first = build_agent(settings, model=model, checkpointer=saver)
    context = RuntimeContext(settings=settings, thread_id="t-cli-resume")
    config = {"configurable": context.configurable()}
    result = first.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config=config,
        context=context,
    )
    assert result.get("__interrupt__")
    assert build.exists()
    restarted = build_agent(settings, model=model, checkpointer=saver)
    return restarted, context, config, build


def test_cli_resume_approve_executes_after_restart(tmp_path: Path) -> None:
    """恢复输入来自 checkpoint，新装配的 Agent 能继续执行被批准的命令。"""
    restarted, context, config, build = _pending_setup(tmp_path)

    assert len(_pending_approval_requests(restarted, config)) == 1
    result = resume_pending_approval(restarted, context, config, True)

    assert result is not None
    assert not build.exists()
    assert _pending_approval_requests(restarted, config) == []


def test_cli_resume_reject_keeps_directory(tmp_path: Path) -> None:
    """拒绝决策同样能跨装配恢复，且不执行被挂起的命令。"""
    restarted, context, config, build = _pending_setup(tmp_path)

    result = resume_pending_approval(restarted, context, config, False)

    assert result is not None
    assert build.exists()
    assert _pending_approval_requests(restarted, config) == []


def test_cli_resume_without_pending_returns_none(tmp_path: Path) -> None:
    """会话没有挂起中断时不构造恢复输入。"""
    settings = Settings(_env_file=None, workspace_root=tmp_path, checkpointer_type="memory")
    agent = build_agent(
        settings,
        model=ScriptedChatModel(script=[AIMessage(content="好。", id="a1")]),
        checkpointer=InMemorySaver(),
    )
    context = RuntimeContext(settings=settings, thread_id="t-cli-empty")
    config = {"configurable": context.configurable()}

    assert _pending_approval_requests(agent, config) == []
    assert resume_pending_approval(agent, context, config, True) is None


def test_resume_approval_parser_accepts_decision() -> None:
    args = build_parser().parse_args(["--thread-id", "t1", "--resume-approval", "reject"])
    assert args.resume_approval == "reject"


def test_cli_main_blocks_plain_prompt_when_approval_pending(monkeypatch, capsys) -> None:
    """会话停在 interrupt 上时，普通提问被拒绝并提示恢复参数。"""
    from fiagent import main as cli

    settings = Settings(_env_file=None, checkpointer_type="memory")
    interrupt = SimpleNamespace(
        value={"action_requests": [{"name": "shell", "args": {}, "description": ""}]}
    )
    state = SimpleNamespace(tasks=[SimpleNamespace(interrupts=[interrupt])])

    class _PendingAgent:
        def get_state(self, _config):
            return state

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_checkpointer", lambda _s: object())
    monkeypatch.setattr(cli, "build_agent", lambda *_a, **_k: _PendingAgent())
    monkeypatch.setattr(cli, "start_mcp_runtime", lambda _s: SimpleNamespace(close=lambda: None))

    assert cli.main(["--thread-id", "t1", "hi"]) == 1
    assert "--resume-approval" in capsys.readouterr().err


def test_cli_main_reports_no_pending_approval(monkeypatch, capsys) -> None:
    """指定恢复参数但没有挂起中断时，明确告知而不是继续执行普通提问。"""
    from fiagent import main as cli

    settings = Settings(_env_file=None, checkpointer_type="memory")

    class _IdleAgent:
        def get_state(self, _config):
            return SimpleNamespace(tasks=[])

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_checkpointer", lambda _s: object())
    monkeypatch.setattr(cli, "build_agent", lambda *_a, **_k: _IdleAgent())
    monkeypatch.setattr(cli, "start_mcp_runtime", lambda _s: SimpleNamespace(close=lambda: None))

    assert cli.main(["--resume-approval", "approve"]) == 1
    assert "没有挂起的审批请求" in capsys.readouterr().err
