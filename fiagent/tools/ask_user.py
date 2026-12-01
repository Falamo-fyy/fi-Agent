"""ask_user 工具：缺少参数或存在歧义时，向用户收集结构化回答。

**工具本体不回答问题**：真实的答案由界面产生，经 LangGraph ``interrupt()``
恢复后由 :mod:`fiagent.orchestration.graph` 的 ``question`` 节点写成 ``ToolMessage``。
本函数只在"没有被任何一层挂起"时被调用，返回明确的降级说明，绝不伪造用户答案。

参数用 Pydantic 模型声明，模型生成的调用参数会先被校验：题目数量、选项值与
嵌套结构都由 schema 约束，避免把一段自由文本塞进来后让界面无法渲染。
"""

from __future__ import annotations

from langchain.tools import tool
from pydantic import BaseModel, Field

from ..questions import ASK_USER_TOOL, MAX_OPTIONS, MAX_QUESTIONS

_FALLBACK = (
    "[ask_user] 当前运行没有可用的提问交互，无法向用户收集信息。"
    "请基于已有信息继续完成任务；确实缺少必要信息时向用户说明缺什么，不要臆造参数。"
)


class QuestionOption(BaseModel):
    """一个候选项。"""

    value: str = Field(description="回填给模型的值，必须在该问题内唯一")
    label: str = Field(default="", description="界面展示文字；留空时展示 value")
    description: str = Field(default="", description="该选项的补充说明")


class QuestionItem(BaseModel):
    """一个待回答的问题。"""

    question: str = Field(description="问题正文，写成用户能直接理解的一句话")
    description: str = Field(default="", description="补充说明：为什么要问、答案将用于什么")
    options: list[QuestionOption] = Field(
        default_factory=list,
        max_length=MAX_OPTIONS,
        description="候选项；可以为空（此时用户只能自定义输入）",
    )
    multi_select: bool = Field(default=False, description="是否允许多选；默认单选")
    allow_custom: bool = Field(default=True, description="是否允许自定义输入；默认允许")
    required: bool = Field(default=True, description="是否必须作答；默认必填")
    placeholder: str = Field(default="", description="自定义输入框的占位提示")


class AskUserArgs(BaseModel):
    """ask_user 的调用参数。"""

    purpose: str = Field(default="", description="本次提问的目的，例如：补全订单追踪查询参数")
    questions: list[QuestionItem] = Field(
        min_length=1,
        max_length=MAX_QUESTIONS,
        description="一次最多 6 个问题；只问完成任务必需的信息",
    )


@tool(ASK_USER_TOOL, args_schema=AskUserArgs)
def ask_user(questions: list[QuestionItem], purpose: str = "") -> str:
    """在需要用户补充信息或消除歧义时提问，拿到回答后继续执行原任务。

    适用场景：调用其它工具缺少必需参数且无法从上下文推断；存在多个同样合理的
    目标、环境、时间范围或处理方式；继续执行会产生难以撤销的副作用而用户尚未
    明确选择。不要用它询问可以用工具查到的信息，也不要重复询问用户已经给出的信息。

    每个问题给出 2-4 个互斥的候选项，并按需要开启 allow_custom 让用户填写其它值；
    一次把相关信息问全，不要为了一个任务连续多轮提问。答案会以工具结果返回，
    收到后必须按答案继续执行原任务。

    Args:
        purpose: 本次提问的目的。
        questions: 待回答的问题清单。
    """
    # 实际链路不会走到这里：挂起由中间件 / 图节点完成，工具调用会被短路。
    return _FALLBACK


__all__ = [
    "ASK_USER_TOOL",
    "AskUserArgs",
    "QuestionItem",
    "QuestionOption",
    "ask_user",
]
