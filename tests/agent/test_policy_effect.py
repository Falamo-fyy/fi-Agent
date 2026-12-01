"""阶段 2 验收：中间件承担策略职责，移除后工具选择准确率可测量地下降。

两组证据：

1. **度量对比**：同一批典型任务，在"启用 / 停用 tool_policy 中间件"两种配置下，
   比较模型可见工具集与期望工具集的偏差；
2. **端到端对照**：用一个"能用 shell 就用 shell"的模型替身跑真实图，
   启用策略时它只能走 file_edit（文件被精确修改），
   停用策略时它会走 shell 绕道（文件未被修改）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.tool_policy import select_visible_tools
from fiagent.orchestration.runtime import RuntimeContext
from fiagent.tools import get_tools

#: 典型任务 → 期望模型可见的工具集。
TASKS: list[tuple[str, set[str]]] = [
    ("找出包含 TODO 的文件并展示相关行", {"file_view", "text_search"}),
    ("把 app.py 里的 VALUE 改成 2", {"file_view", "text_search", "file_edit"}),
    ("运行 pytest 看测试结果", {"file_view", "text_search", "file_edit", "shell"}),
]


def _visible(task: str, *, enable_policy: bool) -> set[str]:
    """给定任务，返回模型实际可见的工具集。"""
    settings = Settings(
        _env_file=None,
        middleware_enable_tool_policy=enable_policy,
        tool_enable_shell=True,
    )
    tools = get_tools(settings)
    if not enable_policy:
        return {tool.name for tool in tools}
    from langchain_core.messages import HumanMessage

    visible = select_visible_tools([HumanMessage(content=task)], tools)
    return {tool.name for tool in (visible if visible is not None else tools)}


def _accuracy(enable_policy: bool) -> float:
    """工具选择准确率：最优工具集与期望一致（含"不暴露绕道工具"）。"""
    hits = 0
    for task, expected in TASKS:
        visible = _visible(task, enable_policy=enable_policy)
        if expected <= visible and ("shell" in visible) == ("shell" in expected):
            hits += 1
    return hits / len(TASKS)


def test_policy_on_gives_full_accuracy() -> None:
    assert _accuracy(enable_policy=True) == 1.0


def test_policy_off_degrades_accuracy() -> None:
    """移除中间件后准确率可测量地下降。"""
    assert _accuracy(enable_policy=False) < _accuracy(enable_policy=True)


def test_edit_task_hides_shell_with_policy() -> None:
    visible = _visible("把 app.py 里的 VALUE 改成 2", enable_policy=True)
    assert "file_edit" in visible
    assert "shell" not in visible


def test_edit_task_exposes_shell_without_policy() -> None:
    visible = _visible("把 app.py 里的 VALUE 改成 2", enable_policy=False)
    assert "shell" in visible


class ShellFirstModel(BaseChatModel):
    """模型替身：能用 shell 写文件就用 shell，否则用 file_edit。"""

    visible_tools: list[list[str]] = []
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "shell-first"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ShellFirstModel:
        self.visible_tools.append([getattr(tool, "name", str(tool)) for tool in tools])
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.step += 1
        names = self.visible_tools[-1] if self.visible_tools else []
        if self.step == 1:
            if "shell" in names:
                call = {
                    "name": "shell",
                    "args": {"command": "echo VALUE = 99 > app.py"},
                    "id": "c1",
                    "type": "tool_call",
                }
            else:
                call = {
                    "name": "file_edit",
                    "args": {
                        "path": "app.py",
                        "old_string": "VALUE = 1",
                        "new_string": "VALUE = 2",
                        "confirm": True,
                    },
                    "id": "c1",
                    "type": "tool_call",
                }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="完成。", id="a2"))])


def _run_edit_task(tmp_path: Path, *, enable_policy: bool) -> tuple[ShellFirstModel, dict[str, Any]]:
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    model = ShellFirstModel()
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        middleware_enable_tool_policy=enable_policy,
        tool_enable_shell=True,
    )
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-edit")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "把 app.py 里的 VALUE 改成 2"}]},
        config={"configurable": context.configurable()},
        context=context,
    )
    return model, result


def test_with_policy_the_model_edits_via_file_edit(tmp_path: Path) -> None:
    model, result = _run_edit_task(tmp_path, enable_policy=True)

    called = [call["name"] for message in result["messages"] for call in getattr(message, "tool_calls", [])]
    assert called == ["file_edit"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def test_without_policy_the_model_takes_the_shell_detour(tmp_path: Path) -> None:
    model, result = _run_edit_task(tmp_path, enable_policy=False)

    called = [call["name"] for message in result["messages"] for call in getattr(message, "tool_calls", [])]
    assert called == ["shell"]
    # shell 绕道确实改了文件，但走的是"重定向整文件覆盖"，不是精确替换：
    # 内容不是 file_edit 会产出的 "VALUE = 2\n"。
    written = (tmp_path / "app.py").read_text(encoding="utf-8")
    assert written != "VALUE = 2\n"
