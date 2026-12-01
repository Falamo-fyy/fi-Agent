"""工具可见性策略：按用户意图收窄模型可见的工具子集（纯函数）。

**为什么在编排层而不是各个工具里**：提示词只是"建议"，模型仍可能调用不该调用的
工具。用 ``model.bind_tools(visible)`` 直接收窄模型可见的工具集是**确定性约束**，
不依赖模型自觉遵守；同时规则表集中在本文件，新增规则不碰其它节点、工具或装配代码。

规则语义：

* 每条规则声明"命中该意图时应当可见的工具集合"与"触发该意图的关键词"；
* 命中的多条规则取**并集**——同时出现"读"和"改"两种意图时，读写工具都可见；
* **独占意图**：规则可用 ``suppresses`` 声明被抑制的规则名；该规则命中时，被抑制
  的规则即使同时命中也不参与收窄（其工具被隐藏）。抑制名单只写在规则表里，
  判定函数不做任何按规则名的特判；
* **状态驱动**：模型在本次对话中已经调用过的工具必须继续可见，
  否则多轮编辑会在下一轮把 ``file_edit`` 藏起来，任务无法推进；
* 没有任何规则命中时不收窄（保持全部工具可见），避免误伤；
* 收窄结果与请求中真实存在的工具取交集；若交集为空则放行全部，避免把模型逼死；
* **MCP 工具始终可见、不参与收窄**：规则表按中文/英文意图关键词枚举工具名，
  而 MCP 工具名由外部配置决定（``mcp__<server>__<tool>``），规则表不可能枚举全。
* **ask_user 始终可见**：补齐参数 / 澄清歧义的需求可以出现在任何意图下。

关键词按子串匹配（中英文皆可），新增意图类型时只改本文件的规则表。
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool

from ..mcp.constants import is_mcp_tool
from ..questions import ASK_USER_TOOL


@dataclass(frozen=True)
class ToolPolicyRule:
    """一条工具可见性规则。

    Attributes:
        name: 规则名，便于日志与调试。
        tools: 命中该规则时应当可见的工具名。
        keywords: 触发该规则的用户意图关键词（任一命中即触发）。
        suppresses: 本规则命中时需要抑制（不参与收窄）的其他规则名。
            用于"独占意图"：被抑制规则即使同时命中，其工具也不进入可见集合。
            缺省为空，即与所有其它命中规则取并集。
    """

    name: str
    tools: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    suppresses: tuple[str, ...] = ()


#: 默认规则表。新增工具或新增意图类型时，只在这里加规则，不改其它层。
DEFAULT_RULES: tuple[ToolPolicyRule, ...] = (
    ToolPolicyRule(
        name="read_only",
        tools=("file_view", "text_search", "skill_read"),
        keywords=(
            "查看", "读取", "读一下", "看一下", "看看", "列出", "显示",
            "搜索", "查找", "检索", "找出", "包含", "在哪", "有哪些",
            "read", "search", "find", "list", "show", "locate", "grep",
        ),
    ),
    ToolPolicyRule(
        name="edit",
        tools=("file_view", "text_search", "file_edit"),
        keywords=(
            "修改", "编辑", "替换", "改成", "写入", "新增", "添加", "更新", "重构",
            "重命名", "改名", "调整", "格式化",
            "edit", "modify", "replace", "write", "refactor", "rename",
        ),
    ),
    ToolPolicyRule(
        name="command",
        tools=("file_view", "text_search", "file_edit", "shell"),
        keywords=(
            "运行", "执行", "跑", "测试", "安装", "依赖", "提交",
            # 删除类意图必须能看见 shell：四个工具里没有删除能力，
            # 删除只能靠 shell（且会触发人工授权）。若归到 edit 规则，
            # shell 会被隐藏 → 用户想删东西时 Agent 无路可走（策略死锁）。
            "删除", "删掉", "清理", "清除", "移除",
            "run", "execute", "test", "pytest", "install", "commit", "git",
        ),
    ),
)


def latest_user_text(messages: Sequence[BaseMessage]) -> str:
    """取最近一条用户消息的文本（用于意图识别）。

    斜杠命令注入的指令块也在 HumanMessage 里，它不是用户说的话，
    也包含"测试/执行"等泛化词，参与意图识别会把工具集收窄到错误的规则上。
    """
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            text = content if isinstance(content, str) else str(content)
            if text.lstrip().startswith("<!-- fiagent-skill:"):
                continue
            return text
    return ""


def used_tool_names(messages: Sequence[BaseMessage]) -> set[str]:
    """本轮对话中模型已经调用过的工具名。"""
    used: set[str] = set()
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name:
                used.add(name)
    return used


def rule_matches(rule: ToolPolicyRule, messages: Sequence[BaseMessage]) -> bool:
    """规则是否命中（按最近一条用户消息的意图关键词）。"""
    if not rule.keywords:
        return False
    text = latest_user_text(messages).lower()
    if not text:
        return False
    return any(keyword.lower() in text for keyword in rule.keywords)


def select_visible_tools(
    messages: Sequence[BaseMessage],
    tools: Sequence[BaseTool],
    rules: Sequence[ToolPolicyRule] = DEFAULT_RULES,
) -> list[BaseTool] | None:
    """计算模型可见的工具子集（纯函数）。

    返回 ``None`` 表示不收窄（没有意图规则命中）。命中规则默认取并集；
    规则的 ``suppresses`` 声明独占收窄（见 :class:`ToolPolicyRule`）。
    """
    matched = [rule for rule in rules if rule_matches(rule, messages)]
    # 独占意图：被抑制的规则即使同时命中也不参与收窄；抑制名单来自规则表，
    # 这里不做任何按规则名的特判。
    suppressed = {name for rule in matched for name in rule.suppresses}
    matched = [rule for rule in matched if rule.name not in suppressed]

    if not matched:
        return None

    allowed: set[str] = set()
    for rule in matched:
        allowed.update(rule.tools)
    # 状态驱动：模型已经用过的工具必须继续可见。
    allowed.update(used_tool_names(messages))
    # MCP 工具按前缀整体豁免；ask_user 在任意意图下都要可见（理由见模块文档）。
    narrowed = [
        tool
        for tool in tools
        if tool.name in allowed or is_mcp_tool(tool.name) or tool.name == ASK_USER_TOOL
    ]
    # 结果与真实工具取交集为空时放行全部，避免把模型逼死。
    return narrowed or list(tools)
