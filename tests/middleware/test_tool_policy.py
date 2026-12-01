"""工具可见性策略测试：可见工具集按意图收窄（纯函数）。"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from fiagent.orchestration.tool_policy import (
    DEFAULT_RULES,
    ToolPolicyRule,
    latest_user_text,
    select_visible_tools,
)
from fiagent.tools import TOOL_REGISTRY


def _visible_names(user_text: str, *, rules=DEFAULT_RULES) -> list[str]:
    """给定用户输入，返回收窄后的工具名列表。"""
    tools = list(TOOL_REGISTRY.values())
    visible = select_visible_tools([HumanMessage(content=user_text)], tools, rules)
    selected = visible if visible is not None else tools
    return [tool.name for tool in selected]


def test_read_intent_excludes_edit_and_shell() -> None:
    names = _visible_names("找出包含 TODO 的文件并展示相关行")
    # 只读意图：只读文件工具可见；ask_user 始终可见
    assert names == ["file_view", "text_search", "skill_read", "ask_user"]
    assert "file_edit" not in names
    assert "shell" not in names


def test_edit_intent_includes_file_edit() -> None:
    names = _visible_names("把 config.py 里的 timeout 改成 30")
    assert "file_edit" in names
    assert "shell" not in names


def test_command_intent_keeps_shell() -> None:
    names = _visible_names("运行 pytest 测试")
    assert "shell" in names


def test_mixed_intent_uses_union() -> None:
    names = _visible_names("查看配置并修改 timeout")
    assert "file_view" in names
    assert "file_edit" in names


def test_unmatched_intent_does_not_narrow() -> None:
    assert select_visible_tools(
        [HumanMessage(content="优化一下这个项目的性能")], list(TOOL_REGISTRY.values())
    ) is None


def test_delete_intent_can_see_shell() -> None:
    """删除意图必须能看到 shell：内置工具没有删除能力，否则任务无路可走。

    真实事故：删除曾被归到 edit 规则 → shell 被隐藏 → 用户想删目录时 Agent 干不了活。
    """
    names = _visible_names("删除 build 目录")
    assert "shell" in names
    assert "file_view" in names


def test_skill_injection_message_is_not_user_intent() -> None:
    """斜杠命令注入的指令块不是用户说的话，不能参与意图判定。"""
    messages = [
        HumanMessage(content="帮我写个快速排序"),
        HumanMessage(content="<!-- fiagent-skill:review -->\n……执行测试……"),
    ]
    assert latest_user_text(messages) == "帮我写个快速排序"


def test_narrowing_never_empties_the_tool_set() -> None:
    tools = [TOOL_REGISTRY["file_view"]]
    visible = select_visible_tools([HumanMessage(content="查看文件")], tools)
    assert visible is not None
    assert [tool.name for tool in visible] == ["file_view"]


def test_used_tool_stays_visible_during_an_edit_flow() -> None:
    """模型已经用过 file_edit，后续只读意图不应把 file_edit 藏起来。"""
    messages = [
        HumanMessage(content="再看看有没有问题"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "file_edit", "args": {"path": "a.py"}, "id": "c1", "type": "tool_call"}
            ],
        ),
    ]
    tools = list(TOOL_REGISTRY.values())
    visible = select_visible_tools(messages, tools)
    assert visible is not None
    names = [tool.name for tool in visible]
    assert "file_edit" in names
    assert "shell" not in names


def test_exclusive_rule_suppresses_other_intents() -> None:
    """抑制关系只声明在规则表里，判定函数不做按规则名的特判。"""
    rules = (
        *DEFAULT_RULES,
        ToolPolicyRule(
            name="review_only",
            tools=("file_view",),
            keywords=("代码审查",),
            suppresses=("edit", "command"),
        ),
    )
    names = _visible_names("代码审查并修改这个文件，然后运行测试", rules=rules)
    assert names == ["file_view", "ask_user"]
    assert "file_edit" not in names
    assert "shell" not in names


def test_custom_rule_is_honored_without_code_changes() -> None:
    rules = (
        *DEFAULT_RULES,
        ToolPolicyRule(name="future_domain", tools=("file_view", "text_search"), keywords=("未来业务域",)),
    )
    names = _visible_names("排查未来业务域的问题并修改配置", rules=rules)
    assert {"file_view", "text_search", "file_edit"} <= set(names)
