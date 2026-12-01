"""测试支撑：脚本化假模型。

用于在不联网、不消耗真实 token 的前提下驱动完整 Agent 图，
从而断言"模型实际调用了哪些工具""模型实际看到了哪些工具与提示词"。
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool


class ScriptedChatModel(BaseChatModel):
    """按脚本顺序返回预设回复的假模型。"""

    script: list[AIMessage] = []
    seen_messages: list[list[BaseMessage]] = []
    bound_tools: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """按调用次序返回脚本中的第 N 条回复。"""
        self.seen_messages.append(list(messages))
        index = min(len(self.seen_messages) - 1, len(self.script) - 1)
        return ChatResult(generations=[ChatGeneration(message=self.script[index])])

    def bind_tools(self, tools: Sequence[BaseTool | dict[str, Any]], **kwargs: Any) -> ScriptedChatModel:
        """记录每次调用时模型可见的工具集合，然后返回自身。"""
        self.bound_tools.append([getattr(tool, "name", str(tool)) for tool in tools])
        return self


class ChunkedChatModel(ScriptedChatModel):
    """真流式假模型：把每条脚本回复拆成多个增量块（token / tool_call 增量）。

    ``ScriptedChatModel`` 走默认的非流式路径（整条消息一次性返回），
    驱动不了 ``stream_mode="messages"`` 的 token 事件；本类实现 ``_stream``，
    按 OpenAI / Anthropic SDK 的真实形态增量吐块，用来验证 Web 事件流的
    token 与 ``tool_call_chunks`` 累积逻辑。

    ``chunk_delay`` 让每块之间停顿若干秒，供“取消信号落在流式中途”的用例使用；
    默认 0 表示不作停顿。
    """

    chunk_delay: float = 0.0

    def _stream(  # type: ignore[override]
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        self.seen_messages.append(list(messages))
        index = min(len(self.seen_messages) - 1, len(self.script) - 1)
        message = self.script[index]

        for call_index, call in enumerate(message.tool_calls or []):
            args_json = json.dumps(call["args"], ensure_ascii=False)
            split = max(len(args_json) // 2, 1)
            # 第一块带 id + name（与真实 SDK 增量一致），第二块只补参数尾巴。
            # index 必须按调用递增：并行调用共用 index 会被框架合并成一个畸形调用。
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": call["name"], "args": args_json[:split], "id": call["id"], "index": call_index}
                    ],
                )
            )
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[{"name": "", "args": args_json[split:], "id": None, "index": call_index}],
                )
            )

        text = message.content if isinstance(message.content, str) else ""
        # 每 2 个字符一块，制造真实感的增量
        # 有 chunk_delay 时块间停顿，给取消信号留出落在流中途的时间窗
        for start in range(0, len(text), 2):
            if self.chunk_delay:
                time.sleep(self.chunk_delay)
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[start : start + 2]))


class TrickleChatModel(ChunkedChatModel):
    """慢速流式假模型：每块之间停顿 ``chunk_delay`` 秒。

    用于"取消信号落在模型流式中途"的用例：真实故障里用户停止时模型还在吐块，
    ``call_model`` 抛 ``TurnCancelled`` 使整个 super-step 失败、不提交任何消息。
    增量逻辑与 :class:`ChunkedChatModel` 共用，本类只改默认停顿。
    """

    chunk_delay: float = 0.05


class ThinkingChatModel(ChunkedChatModel):
    """带扩展思考的流式假模型。

    按 Anthropic 的真实形态增量吐 ``thinking`` 内容块（片段），最后补一个
    只带 ``signature``、``thinking`` 为空的收尾块——用来验证 ``reasoning``
    事件只包含真正的思考文本，且不会混进回答 token。
    """

    reasoning: str = "先确认需求，再给出结论。"

    def _stream(  # type: ignore[override]
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        self.seen_messages.append(list(messages))
        index = min(len(self.seen_messages) - 1, len(self.script) - 1)
        message = self.script[index]

        for start in range(0, len(self.reasoning), 4):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=[{"type": "thinking", "thinking": self.reasoning[start : start + 4], "index": 0}]
                )
            )
        # signature 收尾块：thinking 为空，必须被忽略
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=[{"signature": "sig", "type": "thinking", "thinking": ""}])
        )

        text = message.content if isinstance(message.content, str) else ""
        for start in range(0, len(text), 2):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[start : start + 2]))


def make_tool_runtime(settings: Any, *, tools: list[BaseTool] | None = None) -> ToolRuntime:
    """构造一个工具运行时对象（供工具包装的单测直接调用使用）。"""
    from langchain.tools import ToolRuntime

    from fiagent.orchestration.runtime import RuntimeContext

    return ToolRuntime(
        state={},
        context=RuntimeContext(settings=settings),
        config={"configurable": {"thread_id": "test"}},
        stream_writer=lambda *_: None,
        tool_call_id="call-1",
        store=None,
        tools=tools or [],
    )


# --------------------------------------------------------------------------- 客户端
#: 默认测试身份。单用户本地部署下所有请求都归属同一个 principal。
TEST_PRINCIPAL = "local"


def api_client(app: Any):
    """构造免签名的 TestClient（单用户本地模式）。

    身份由 ``LocalPrincipalMiddleware`` 从配置注入，测试不需要也不应该自己签名。
    """
    from fastapi.testclient import TestClient

    return TestClient(app)
