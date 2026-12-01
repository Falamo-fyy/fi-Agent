"""阶段 1 验收：只读任务只用 file_view / text_search，全程不调用 shell。

用脚本化假模型驱动完整 Agent 图（LangGraph 状态机），断言三件事：

1. 模型**实际调用**的工具只有只读工具；
2. 模型**实际可见**的工具集已被 tool_policy 中间件收窄（shell 不可见）；
3. 动态系统提示词里的"可用工具"与实际可见工具一致。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext
from tests.support import ScriptedChatModel

USER_TASK = "找出包含 TODO 的文件并展示相关行"


def _prepare(tmp_path: Path) -> tuple[ScriptedChatModel, Settings]:
    (tmp_path / "app.py").write_text("def f():\n    # TODO: 修复\n    return 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("普通说明\n", encoding="utf-8")

    script = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "text_search", "args": {"query": "TODO"}, "id": "call_1", "type": "tool_call"}
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "file_view", "args": {"path": "app.py"}, "id": "call_2", "type": "tool_call"}
            ],
        ),
        AIMessage(content="app.py 第 2 行包含 TODO。", id="ai_final"),
    ]
    model = ScriptedChatModel(script=script)
    settings = Settings(_env_file=None, workspace_root=tmp_path, tool_enable_shell=True)
    return model, settings


def _run(model: ScriptedChatModel, settings: Settings):
    agent = build_agent(settings, model=model)
    context = RuntimeContext(settings=settings, thread_id="t-readonly")
    return agent.invoke(
        {"messages": [{"role": "user", "content": USER_TASK}]},
        config={"configurable": context.configurable()},
        context=context,
    )


def test_only_read_tools_are_called(tmp_path: Path) -> None:
    model, settings = _prepare(tmp_path)
    result = _run(model, settings)

    called = [call["name"] for message in result["messages"] for call in getattr(message, "tool_calls", [])]
    assert called == ["text_search", "file_view"]
    assert "shell" not in called


def test_visible_tools_are_narrowed(tmp_path: Path) -> None:
    model, settings = _prepare(tmp_path)
    _run(model, settings)

    assert model.bound_tools, "模型应当至少被调用一次"
    # 第一次模型调用时可见的工具：只有只读工具 + 始终可见的 ask_user，
    # shell 与 file_edit 均不可见。
    assert model.bound_tools[0] == ["file_view", "text_search", "skill_read", "ask_user"]


def test_prompt_lists_the_visible_tools(tmp_path: Path) -> None:
    model, settings = _prepare(tmp_path)
    _run(model, settings)

    system_message = model.seen_messages[0][0]
    assert system_message.type == "system"
    text = system_message.text
    assert "可用工具：file_view, text_search, skill_read" in text
    assert "查看文件或目录内容 → file_view" in text
    assert "按内容关键字或文件名搜索 → text_search" in text
    assert "Skill 指令指向的 references/ 详细资料 → skill_read" in text
    assert "shell 未启用" in text or "shell 使用边界" in text


def test_tool_results_are_usable(tmp_path: Path) -> None:
    model, settings = _prepare(tmp_path)
    result = _run(model, settings)

    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert tool_messages
    assert "app.py:2" in tool_messages[0].content
    assert "def f():" in tool_messages[1].content


def test_final_answer_is_returned(tmp_path: Path) -> None:
    model, settings = _prepare(tmp_path)
    result = _run(model, settings)
    assert result["messages"][-1].content == "app.py 第 2 行包含 TODO。"
