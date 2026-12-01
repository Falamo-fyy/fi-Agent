"""人工授权的**纯逻辑**：判定、载荷处理、决策结构。

LangChain 内置的 ``HumanInTheLoopMiddleware`` 负责"挂起 / 恢复"，本模块只做
与界面无关的部分：

* :func:`needs_approval` —— 一次工具调用是否需要人工审批（两条编排链路共用）；
* :func:`extract_action_requests` 从中断里取出待审批的动作；
* :func:`describe_call` 把动作渲染成给人看的文本；
* :func:`build_decisions` 把人的选择转成恢复用的决策结构。

CLI（交互式询问）、Web（审批面板）、冒烟脚本（无人值守自动拒绝）都复用这同一套逻辑。

**为什么判定放在这里而不是编排里**：审批节点走条件边，CLI 与 Web 走同一套
判定函数；两者必须给出同一个结论。在各自位置写一份，等价于让"什么算危险操作"
有两处真相——新增一种审批来源时必然漏改一边。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .command_policy import CommandPolicy
from ..mcp.constants import is_mcp_tool, mcp_server_of
from ..mcp.registry import approval_required_tools

#: 需要按命令内容判定审批的唯一内置工具。
_SHELL_TOOL = "shell"


def needs_approval(tool_name: str, args: Mapping[str, Any], policy: CommandPolicy) -> bool:
    """判断一次工具调用是否需要人工审批（纯函数）。

    判定来源按优先级：

    1. **MCP 工具**：由所属 server 的 ``approval`` 开关决定（配置在
       :mod:`fiagent.mcp.registry`）。外部工具的语义由 server 定义，无法用命令正则分析；
    2. **shell**：按命令三级策略（放行 / 需授权 / 绝对禁止），与 safety 护栏同口径；
    3. **其余内置工具**：不需要审批（读写范围已由工作区边界约束）。

    Args:
        tool_name: 工具名。
        args: 模型生成的调用参数。
        policy: 命令策略实例（由调用方持有，避免每次判定重建正则）。

    Returns:
        是否需要挂起等待人工授权。
    """
    if tool_name in approval_required_tools():
        return True
    if tool_name != _SHELL_TOOL:
        return False
    return policy.evaluate(str(args.get("command", "") or "")).needs_approval


def describe_mcp_call(tool_call: Mapping[str, Any]) -> str:
    """MCP 工具调用的审批说明。

    中间件的 ``description`` 工厂与显式 StateGraph 的审批节点共用此函数，
    避免两套编排给出不同的审批文案。

    **只说"为什么"，不重复"是什么"**：工具名与参数由中断载荷里的
    ``name`` / ``args`` 单独携带，界面（Web 审批卡片、CLI）各自会渲染一遍。
    这里若再把工具名和参数拼进 ``description``，同一个信息会在界面上出现两次
    （卡片里参数既有纯文本又有 JSON 块），可读性反而变差。因此 ``description``
    只保留**为什么需要授权**这一层语义：

    * 外部工具的语义由 server 决定，无法用命令正则分析，所以一律要人工确认；
    * 具体调哪个 server 的哪个工具、参数是什么，由 ``name`` / ``args`` 负责展示。
    """
    server = mcp_server_of(tool_call.get("name", ""))
    if server:
        return f"需要授权调用外部工具（{server} 服务）"
    return "需要授权调用外部工具"


def describe_shell_call(tool_call: Mapping[str, Any]) -> str:
    """shell 工具调用的审批说明。

    与 :func:`describe_mcp_call` 同一原则：``description`` 只说"为什么"，不把
    命令原文再抄一遍——命令本身由 ``args["command"]`` 携带，界面会单独渲染。
    这里额外说明命中的是哪条策略，让用户知道**为什么**这条命令需要人工确认，
    而不是只知道"有命令要执行"。
    """
    return "需要授权执行命令行命令"


def describe_call(tool_call: Mapping[str, Any]) -> str:
    """按工具类型分派审批说明（审批节点与 CLI / Web 共用）。"""
    name = tool_call.get("name", "")
    if is_mcp_tool(name):
        return describe_mcp_call(tool_call)
    return describe_shell_call(tool_call)


def extract_action_requests(source: Any) -> list[dict[str, Any]]:
    """从中断载荷中取出待审批的动作清单。

    ``source`` 可以是：

    * ``GraphInterrupt`` 异常（子图内中断时以异常形式浮现）；
    * ``Interrupt`` 对象列表（根图 ``invoke()`` 返回的 ``__interrupt__``）；
    * 单个 ``Interrupt`` 对象；
    * 已经是 ``HITLRequest`` 的字典。
    """
    if isinstance(source, BaseException):
        items = source.args[0] if source.args else []
    elif isinstance(source, dict):
        items = [source]
    elif isinstance(source, (list, tuple)):
        items = list(source)
    else:
        items = [source]

    requests: list[dict[str, Any]] = []
    for item in items:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            for request in value.get("action_requests", []) or []:
                requests.append(dict(request))
    return requests


def format_request(request: dict[str, Any]) -> str:
    """把一个待审批动作渲染成给人看的文本。"""
    name = request.get("name", "tool")
    args = request.get("args", {}) or {}
    description = request.get("description", "")
    lines = [f"工具：{name}", f"参数：{args}"]
    if description:
        lines.append(f"说明：{description}")
    return "\n".join(lines)


def build_decisions(approvals: list[bool], *, reject_reason: str = "用户拒绝了该操作") -> dict[str, Any]:
    """把"批不批"的布尔列表转成恢复用的决策结构。"""
    decisions: list[dict[str, Any]] = []
    for approved in approvals:
        if approved:
            decisions.append({"type": "approve"})
        else:
            decisions.append({"type": "reject", "message": reject_reason})
    return {"decisions": decisions}
