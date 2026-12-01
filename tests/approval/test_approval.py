"""人工授权测试：危险操作挂起 → 用户决策 → 恢复执行。

覆盖三条路径：

1. 策略层：删除类命令判定为"需授权"，绝对禁止的命令判定为"拒绝"；
2. 端到端：Agent 真的挂起（``GraphInterrupt``），批准后执行、拒绝后不执行；
3. 载荷处理：中断 → 请求清单 → 决策结构。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from fiagent.orchestration.factory import build_agent
from fiagent.guardrails.approval import build_decisions, extract_action_requests, format_request
from fiagent.guardrails.command_policy import CommandPolicy
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from tests.support import ScriptedChatModel

DANGEROUS = "rmdir /s /q build"


def _settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        tool_enable_shell=True,
        checkpointer_type="memory",
        **overrides,
    )


def _agent(settings: Settings, model: ScriptedChatModel):
    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def _model(command: str) -> ScriptedChatModel:
    return ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "shell", "args": {"command": command}, "id": "c1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )


# ------------------------------------------------------------------ 策略层


def test_deletion_is_approval_not_deny() -> None:
    decision = CommandPolicy(Settings(_env_file=None)).evaluate("rmdir /s /q build")
    assert decision.action == "approve"
    assert decision.needs_approval


def test_absolute_deny_stays_deny() -> None:
    decision = CommandPolicy(Settings(_env_file=None)).evaluate("rm -rf /")
    assert decision.action == "deny"
    assert decision.blocked


def test_harmless_command_is_allowed() -> None:
    decision = CommandPolicy(Settings(_env_file=None)).evaluate("pytest -q")
    assert decision.action == "allow"


# ------------------------------------------------------------------ 端到端


def test_dangerous_command_interrupts_and_can_be_approved(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path)
    agent = _agent(settings, _model(DANGEROUS))
    context = RuntimeContext(settings=settings, thread_id="t-approve")
    config = {"configurable": context.configurable()}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config=config,
        context=context,
    )
    # 根图上中断以 __interrupt__ 形式返回，工具尚未执行
    interrupts = result.get("__interrupt__")
    assert interrupts, "应当产生人工授权中断"
    assert build.exists()
    requests = extract_action_requests(interrupts)
    assert requests and requests[0]["args"]["command"] == DANGEROUS

    # 用户批准 → 恢复执行
    agent.invoke(
        Command(resume=build_decisions([True])),
        config=config,
        context=context,
    )
    assert not build.exists()


def test_dangerous_command_can_be_rejected(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path)
    agent = _agent(settings, _model(DANGEROUS))
    context = RuntimeContext(settings=settings, thread_id="t-reject")
    config = {"configurable": context.configurable()}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config=config,
        context=context,
    )
    assert result.get("__interrupt__")

    result = agent.invoke(
        Command(resume=build_decisions([False])),
        config=config,
        context=context,
    )
    # 目录仍在，且模型收到"被拒绝"的工具消息
    assert build.exists()
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert "reject" in tool_messages[0].content.lower()


def test_harmless_command_does_not_interrupt(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    agent = _agent(settings, _model("echo hello"))
    context = RuntimeContext(settings=settings, thread_id="t-nointerrupt")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "跑测试"}]},
        config={"configurable": context.configurable()},
        context=context,
    )
    assert not result.get("__interrupt__")
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert "[shell] exit=0" in tool_messages[0].content


def test_approval_disabled_blocks_dangerous_command(tmp_path: Path) -> None:
    """审批中间件停用 → 危险命令被 safety 直接拒绝，不挂起。"""
    build = tmp_path / "build"
    build.mkdir()
    settings = _settings(tmp_path, middleware_enable_approval=False)
    agent = _agent(settings, _model(DANGEROUS))
    context = RuntimeContext(settings=settings, thread_id="t-noapproval")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config={"configurable": context.configurable()},
        context=context,
    )
    assert build.exists()
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert "[safety]" in tool_messages[0].content


# ------------------------------------------------------------------ 载荷处理


def test_extract_and_format_requests() -> None:
    class _Interrupt:
        def __init__(self, value):
            self.value = value

    payload = {
        "action_requests": [
            {"name": "shell", "args": {"command": DANGEROUS}, "description": "需要授权执行命令"}
        ],
        "review_configs": [],
    }

    # 三种形态都能解析：Interrupt 列表 / 单个 Interrupt / HITLRequest 字典
    for source in ([_Interrupt(payload)], _Interrupt(payload), payload):
        requests = extract_action_requests(source)
        assert len(requests) == 1
        text = format_request(requests[0])
        assert "shell" in text
        assert DANGEROUS in text


def test_build_decisions() -> None:
    payload = build_decisions([True, False])
    assert payload["decisions"][0] == {"type": "approve"}
    assert payload["decisions"][1]["type"] == "reject"
