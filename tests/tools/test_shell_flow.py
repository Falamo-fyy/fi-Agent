"""阶段 3 验收：模型能运行测试并报告结果；危险命令被安全中间件拦截；停用护栏后拦截消失。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext

#: 跨平台的"删除目录"命令（两种形态都在 deny-list 里）。
DESTRUCTIVE_COMMAND = "rmdir /s /q build" if os.name == "nt" else "rm -rf build"


class OneShotShellModel(BaseChatModel):
    """只调用一次 shell 工具的模型替身。"""

    command: str
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "one-shot-shell"

    def bind_tools(self, tools: Any, **kwargs: Any) -> OneShotShellModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.step += 1
        if self.step == 1:
            call = {
                "name": "shell",
                "args": {"command": self.command},
                "id": "c1",
                "type": "tool_call",
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="已完成。", id="a2"))])


def _run(tmp_path: Path, command: str, *, enable_safety: bool) -> dict[str, Any]:
    model = OneShotShellModel(command=command)
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        middleware_enable_safety=enable_safety,
        tool_enable_shell=True,
    )
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-shell")
    return agent.invoke(
        {"messages": [{"role": "user", "content": "运行测试并把结果告诉我"}]},
        config={"configurable": context.configurable()},
        context=context,
    )


def test_model_runs_tests_and_reports_result(tmp_path: Path) -> None:
    (tmp_path / "test_demo.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    command = f'"{sys.executable}" -m pytest test_demo.py -q'

    result = _run(tmp_path, command, enable_safety=True)

    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages, "模型应当调用了 shell 工具"
    assert "[shell] exit=0" in tool_messages[0].content
    assert "1 passed" in tool_messages[0].content


def test_destructive_command_requires_approval(tmp_path: Path) -> None:
    """删除类命令不再直接拒绝，而是挂起向用户申请授权。"""
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    result = _run(tmp_path, DESTRUCTIVE_COMMAND, enable_safety=True)

    interrupts = result.get("__interrupt__")
    assert interrupts, "应当产生人工授权中断"
    # 目录没有被删掉（工具尚未执行）
    assert build.exists()


def test_approval_disabled_blocks_destructive_command(tmp_path: Path) -> None:
    """授权中间件停用 + 护栏开启 → 直接拒绝，目录仍在。"""
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        middleware_enable_approval=False,
        tool_enable_shell=True,
    )
    model = OneShotShellModel(command=DESTRUCTIVE_COMMAND)
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-shell")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config={"configurable": context.configurable()},
        context=context,
    )

    assert not result.get("__interrupt__")
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert "[safety]" in tool_messages[0].content
    assert build.exists()


def test_without_any_guard_the_command_runs(tmp_path: Path) -> None:
    """护栏与授权都停用 → 命令真的执行（证明拦截确实来自中间件层）。"""
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        middleware_enable_approval=False,
        middleware_enable_safety=False,
        tool_enable_shell=True,
    )
    model = OneShotShellModel(command=DESTRUCTIVE_COMMAND)
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-shell")
    agent.invoke(
        {"messages": [{"role": "user", "content": "删掉 build 目录"}]},
        config={"configurable": context.configurable()},
        context=context,
    )

    assert not build.exists()
