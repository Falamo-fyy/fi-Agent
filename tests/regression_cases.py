"""回归评估用的任务集与准确率计算（工具选择）。

放在 tests 下而不是 fiagent 包里：它是**质量评估工具**，不是运行时能力，
不需要进入框架分层；``scripts/dev/tool_selection_report.py`` 复用同一份任务集，
保证"测试与报告"永远说的是同一件事。

期望工具集是**静态基线**，不从 ``DEFAULT_RULES`` 推导：规则表写错时回归必须能报错。
配置统一由 :func:`regression_settings` 构造，避免报告脚本与 pytest 因读取不同的
dotenv 得出不同结论。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from fiagent.config import Settings
from fiagent.orchestration.tool_policy import select_visible_tools
from fiagent.questions import ASK_USER_TOOL
from fiagent.tools import get_tools

#: 不参与意图收窄的工具。单独声明而不是写进每条基线：它对所有用例都可见，
#: 复制进每条基线只会让"哪条用例变了"变得难以核对。
ALWAYS_VISIBLE: frozenset[str] = frozenset({ASK_USER_TOOL})


@dataclass(frozen=True)
class RegressionCase:
    """一个典型任务及其期望的工具可见集。

    Attributes:
        name: 用例名。
        task: 用户任务文本。
        expected_tools: 期望的可见工具集。
    """

    name: str
    task: str
    expected_tools: frozenset[str]


def regression_settings(**overrides: Any) -> Settings:
    """回归验证统一使用的配置：不读本地 ``.env``，结果可复现。

    与 ``tests/conftest.py`` 的隔离约定一致；显式打开 shell 以覆盖命令类用例。
    报告脚本与 pytest 共用本函数，配置差异只能通过显式参数产生。
    """
    return Settings(_env_file=None, tool_enable_shell=True, **overrides)


#: 典型任务集。
CASES: tuple[RegressionCase, ...] = (
    RegressionCase(
        name="只读-查看文件",
        task="看看 fiagent/config.py 的内容",
        expected_tools=frozenset({"file_view", "text_search", "skill_read"}),
    ),
    RegressionCase(
        name="只读-搜索关键字",
        task="找出包含 TODO 的文件并展示相关行",
        expected_tools=frozenset({"file_view", "text_search", "skill_read"}),
    ),
    RegressionCase(
        name="编辑-定位替换",
        task="把 app.py 里的 VALUE 改成 2",
        expected_tools=frozenset({"file_view", "text_search", "file_edit"}),
    ),
    RegressionCase(
        name="编辑-重命名",
        task="重命名这个函数",
        expected_tools=frozenset({"file_view", "text_search", "file_edit"}),
    ),
    RegressionCase(
        name="命令-跑测试",
        task="运行 pytest 看测试结果",
        expected_tools=frozenset({"file_view", "text_search", "file_edit", "shell"}),
    ),
    RegressionCase(
        name="命令-删除目录",
        task="删除 build 目录",
        expected_tools=frozenset({"file_view", "text_search", "file_edit", "shell"}),
    ),
    RegressionCase(
        name="命令-查看 git",
        task="看一下 git status",
        expected_tools=frozenset({"file_view", "text_search", "file_edit", "shell", "skill_read"}),
    ),
)


def expected_tools_for(case: RegressionCase, settings: Settings) -> frozenset[str]:
    """该用例在当前配置下的期望可见工具集（与实际启用的工具取交集）。"""
    available = {tool.name for tool in get_tools(settings)}
    return frozenset((case.expected_tools | ALWAYS_VISIBLE) & available)


def visible_tools(task: str, settings: Settings) -> frozenset[str]:
    """给定任务与配置，返回模型实际可见的工具集。"""
    tools = get_tools(settings)
    visible = select_visible_tools([HumanMessage(content=task)], tools)
    return frozenset(tool.name for tool in (visible if visible is not None else tools))


def evaluate(
    settings: Settings,
    cases: tuple[RegressionCase, ...] = CASES,
) -> tuple[float, list[tuple[RegressionCase, frozenset[str]]]]:
    """统计工具选择准确率。

    准确判定的标准：模型可见工具集**恰好等于**期望集合——
    既不能缺少必要工具（该用的用不上），也不该多出绕道工具（比如编辑时看到 shell）。

    期望集合由 :func:`expected_tools_for` 给出：静态基线并上始终可见的工具
    （ask_user），再与"当前实际启用的工具"取交集。策略判定与"工具是否被配置关闭"
    是两件事（例如 shell 关闭时，命令类任务自然看不到 shell）。

    Returns:
        ``(准确率, 明细列表)``；明细里是判错的用例，便于定位误选模式。
    """
    details: list[tuple[RegressionCase, frozenset[str]]] = []
    for case in cases:
        visible = visible_tools(case.task, settings)
        expected = expected_tools_for(case, settings)
        if visible != expected:
            details.append((case, visible))
    accuracy = 1.0 - len(details) / len(cases) if cases else 1.0
    return accuracy, details
