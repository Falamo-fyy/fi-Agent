"""系统提示词：纯函数，无 I/O、无全局状态。

``build_system_prompt`` 是本项目**唯一**的提示词组装入口：``prepare`` 节点调用它，
其它模块不得各自拼字符串。好处有三：

* 提示词可以在不启动 Agent 的情况下独立构造与断言；
* 提示词可以被其它 Agent / 子图复用，不依赖具体编排实现；
* 调整提示词只改这一个文件，不会波及工具实现。

能力声明、工具选择策略与各条工具相关准则都由**当前实际启用的工具集**推导：
配置里关掉某个工具，提示词同步变化，既不会"让模型调用一个不存在的工具"，
也不会在"你是谁"这类问题里声称自己仍具备已关闭的能力。
"""

from __future__ import annotations

import hashlib

from ..config import Settings
from ..questions import ASK_USER_TOOL

# --------------------------------------------------------------------- 分段常量

#: 角色定义与证据要求是静态的；能力声明由当前实际启用的工具生成，
#: 避免工具关闭后提示词仍然声称具备相应能力。
HEADER_IDENTITY = "你是 fiAgent，一个通过工具完成用户任务的通用 Agent"

HEADER_EVIDENCE = (
    "你只看到工具返回的内容与用户的回答，看不到用户屏幕；"
    "所有结论必须来自工具输出或用户回答。"
)

ENVIRONMENT_TEMPLATE = """\
运行环境：

- 环境标识：{app_env}
- 工作目录：{cwd}（相对路径的基准，工具就以它为工作目录；回答中不要输出绝对路径）
- 会话 thread_id：{thread_id}
- 可用工具：{tools}"""

_BYPASS_WARNING = (
    "禁止用 shell 的 cat/head/tail/ls/grep/rg/find/sed/awk/echo 重定向等方式绕道上述工具。"
)

# 静态模板指纹：模板文本变化时缓存键自动变化，不需要人工维护版本号。
# 动态段（能力声明、工具集、工作目录、thread_id）由 state 里完整的 system_prompt 覆盖。
PROMPT_VERSION = hashlib.sha256(
    "\n".join((HEADER_IDENTITY, HEADER_EVIDENCE, ENVIRONMENT_TEMPLATE, _BYPASS_WARNING)).encode("utf-8")
).hexdigest()[:16]


# --------------------------------------------------------------------- 组装函数


def build_header(
    settings: Settings,
    runtime_context: dict[str, object] | None = None,
) -> str:
    """角色与能力说明。

    能力声明按当前实际启用的工具生成：工具关闭后，提示词不再声称具备该能力，
    避免模型在「你是谁」这类问题里复述出并不存在的工具。

    Args:
        settings: 配置对象，决定可用工具集。
        runtime_context: 可选的运行时上下文；其中 ``tools`` 优先于配置。

    Returns:
        角色、能力声明、证据要求三段拼装后的文本。
    """
    capabilities = _capability_labels(tool_names(settings, runtime_context))
    if capabilities:
        ability = "你的能力来自" + "、".join(capabilities) + "。"
    else:
        ability = "当前没有启用任何工具，不要声称具备文件读写、命令执行等能力。"
    return "\n".join((HEADER_IDENTITY, ability, HEADER_EVIDENCE))


def _capability_labels(tools: list[str]) -> list[str]:
    """把工具名映射成能力描述，顺序稳定、不夸大未启用的能力。"""
    names = set(tools)
    labels: list[str] = []
    if "file_view" in names:
        labels.append("查看文件")
    if "text_search" in names:
        labels.append("内容检索")
    if "skill_read" in names:
        labels.append("读取 Skill 参考资料")
    if "file_edit" in names:
        labels.append("修改文件")
    if "shell" in names:
        labels.append("命令执行")
    if any(name.startswith("mcp__") for name in names):
        labels.append("已接入的 MCP 工具")
    if ASK_USER_TOOL in names:
        labels.append(f"{ASK_USER_TOOL}（信息不足时向用户提问）")
    return labels


def build_core_rules(
    settings: Settings,
    runtime_context: dict[str, object] | None = None,
) -> str:
    """行为准则（含工具选择策略）。

    所有会提到具体工具的段落都由当前启用的工具集决定：工具关闭后对应规则不再出现，
    避免提示词与真实能力不一致。
    """
    tools = tool_names(settings, runtime_context)
    names = set(tools)
    has_view = "file_view" in names
    has_search = "text_search" in names
    has_edit = "file_edit" in names
    has_shell = "shell" in names
    has_skill_read = "skill_read" in names
    has_ask = ASK_USER_TOOL in names

    mapping: list[str] = []
    if has_view:
        mapping.append("- 查看文件或目录内容 → file_view")
    if has_search:
        mapping.append("- 按内容关键字或文件名搜索 → text_search")
    if has_skill_read:
        mapping.append("- Skill 指令指向的 references/ 详细资料 → skill_read")
    if has_ask:
        mapping.append("- 缺少必需参数或存在多个合理解释 → ask_user（一次问全，给候选项并允许自定义输入）")
    if has_edit:
        mapping.append("- 修改文件内容 → file_edit（精确替换，不是整文件重写）")
    if has_shell:
        mapping.append("- 执行命令（跑测试 / 看 git 状态或差异 / 安装依赖 / 删除文件或目录） → shell（最后手段）")
    else:
        mapping.append("- 执行命令：当前环境未启用 shell，不要尝试用任何方式执行命令")

    # 只有 shell 与读取/编辑工具同时存在时，才需要约束"不要用 shell 绕道"；
    # shell 单独存在时，它本身就是读取/写入的合法手段。
    if has_shell and (has_view or has_search or has_edit):
        mapping.append(f"   {_BYPASS_WARNING}")

    rules: list[str] = [
        "工具选择（只用下面这条对应关系，不要自己发明别的用法）：\n" + "\n".join(mapping),
    ]

    if has_shell:
        rules.append(
            "shell 使用边界（最后手段）：\n"
            "   - 适用：运行测试（pytest）、查看 git 状态与差异、安装依赖、查看构建产物、\n"
            "     删除文件或目录（删除需要人工授权，系统会询问你）；\n"
            "   - 禁止：代替查看（cat/ls/head/tail）、代替搜索（grep/rg/find）、"
            "代替编辑（echo/重定向/sed -i 写文件）。"
        )
    else:
        rules.append("shell 未启用：任何命令都不执行，直接用可用工具完成任务。")

    if has_view and has_search:
        rules.append("只读任务优先用 file_view；需要跨文件定位关键字时才用 text_search。")
    elif has_view:
        rules.append("只读任务优先用 file_view；不要凭猜测描述文件内容。")
    elif has_search:
        rules.append("需要跨文件定位内容时用 text_search；不要凭猜测描述文件内容。")
    elif has_skill_read:
        rules.append(
            "当前没有通用文件读取工具：工作区文件不可读；只有 Skill 指令明确指出的"
            " references/ 资料可以用 skill_read 读取，不要臆造其它路径或内容。"
        )
    else:
        rules.append("当前没有文件读取工具：不要臆造文件内容或路径，需要时说明缺少读取能力。")

    rules.append(
        "工具输出有截断上限（行数/字符数）：需要完整内容时用更精确的路径或关键字缩小范围，"
        "或按提示里的 offset 继续翻页读取；不要凭截断内容下结论。"
    )

    if has_view:
        rules.append("先看后改：动手前先用 file_view 确认目标内容；不要臆造文件内容、路径或命令结果。")
    else:
        rules.append("不要臆造文件内容、路径或命令结果；结论必须来自工具输出或用户回答。")

    rules.append("回答用用户的语言，先给结论再给依据（文件名 + 行号）；不确定时明确说明还缺什么信息。")

    if has_shell:
        rules.append(
            "命令若被 [safety] 拦截，说明该操作超出本环境的允许范围：不要换一种写法重试，"
            "也不要绕道用解释器（如 python -c）实现同一操作；请改用其它工具或向用户说明。"
        )

    if has_edit:
        if has_view:
            rules.append(
                "编辑流程：先用 file_view 确认要改的原文，再调用 file_edit；"
                "old_string 必须与文件内容逐字一致且在文件中唯一。"
            )
        else:
            rules.append(
                "编辑流程：调用 file_edit 做精确替换；"
                "old_string 必须与文件内容逐字一致且在文件中唯一。"
            )
        rules.append(
            "file_edit 默认只返回 diff 预览、不写盘；确认 diff 正确后，"
            "再次调用 file_edit 并设置 confirm=true 才会真正写入。"
        )
        if has_shell:
            rules.append(
                "反例（禁止）：不要用 bash 写文件——echo > file、cat <<EOF、sed -i、"
                "python -c 'open(...)' 都会绕过精确替换、破坏文件格式且无法核对 diff；"
                "写文件一律用 file_edit。"
            )

    rules.append(
        "引用文件一律用工作区相对路径（如 server/app.py:12），不要输出服务器绝对路径"
        "（盘符或根目录开头的路径）——用户不需要、也不应该看到服务器的目录结构。"
    )

    if has_ask:
        rules.append(
            "ask_user 使用边界：只在无法从上下文或工具结果推断时提问；一次把本次任务需要的信息问全，"
            "每题给出 2-4 个互斥候选项并按需要允许自定义输入；答案返回后必须按答案继续执行原任务，"
            "不要重复提问；用户跳过时不要反复追问，改为说明还缺什么信息。"
        )

    numbered = "\n".join(f"{index}. {rule}" for index, rule in enumerate(rules, start=1))
    return "工作准则：\n\n" + numbered


def build_environment(
    settings: Settings,
    runtime_context: dict[str, object] | None = None,
) -> str:
    """运行时环境段（动态部分）。

    工作目录**不取物理路径**：模型会把物理目录原样复述进回答，等于把服务器目录
    结构发给用户。缺省值固定为 ``.``，与工具执行时的相对基准一致。
    """
    context = runtime_context or {}
    return ENVIRONMENT_TEMPLATE.format(
        app_env=settings.app_env,
        cwd=context.get("cwd", "."),
        thread_id=context.get("thread_id", settings.session_thread_id),
        tools=", ".join(tool_names(settings, runtime_context)),
    )


def build_system_prompt(settings: Settings, runtime_context: dict[str, object] | None = None) -> str:
    """拼装最终系统提示词（纯函数）。

    Args:
        settings: 配置对象，决定环境段的内容与可用工具集。
        runtime_context: 可选的运行时上下文（``cwd`` / ``thread_id`` / ``tools``）。

    Returns:
        header + core_rules + environment 三段拼装后的完整提示词。
    """
    sections = (
        build_header(settings, runtime_context),
        build_core_rules(settings, runtime_context),
        build_environment(settings, runtime_context),
    )
    return "\n\n".join(section.strip() for section in sections) + "\n"


def tool_names(settings: Settings, runtime_context: dict[str, object] | None = None) -> list[str]:
    """当前可用的工具名列表。

    优先使用运行时上下文里给出的工具名（由编排层从真实工具集推导）；
    没有时回退到配置层的开关。
    """
    context = runtime_context or {}
    names = context.get("tools")
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return _enabled_tool_names(settings)


def _enabled_tool_names(settings: Settings) -> list[str]:
    """按配置推断当前启用的工具名（仅用于提示词展示）。"""
    # 局部导入：避免 prompts → tools 的模块级耦合
    from ..tools import get_tools

    return [tool.name for tool in get_tools(settings)]
