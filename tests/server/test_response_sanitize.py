"""响应出口（``iter_agent_events``）与历史序列化的清洗接线测试。

用假 Agent 产生事件，不启动模型、不访问网络。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from fiagent.guardrails.path_sanitize import SanitizeMode
from server.serialization import serialize_messages as _serialize_messages
from server.runner import _sanitize_event, iter_agent_events

ROOT = Path(r"D:\agent\data\workspaces\u7")


def _context(mode: str = "relative") -> SimpleNamespace:
    """最小运行时上下文：只需要 root 与 settings.path_sanitize_mode。"""
    return SimpleNamespace(root=ROOT, settings=SimpleNamespace(path_sanitize_mode=mode))


class _FakeAgent:
    """只为 ``_iter_agent_events_raw`` 提供 stream / get_state 两个方法。"""

    def __init__(self, chunks: list[tuple[object, dict]], final: str = "") -> None:
        self._chunks = chunks
        self._final = final
        self._streamed = False

    def stream(self, *_args, **_kwargs):
        self._streamed = True
        for chunk in self._chunks:
            yield chunk

    def get_state(self, _config):
        # ``done`` 取文按轮截断（基线 = 流式开始前的消息条数），替身必须区分
        # "开始前"与"结束后"的状态，否则基线会把本轮的答案也算成历史。
        messages = [AIMessage(content=self._final)] if (self._final and self._streamed) else []
        return SimpleNamespace(values={"messages": messages}, tasks=[])


def test_token_stream_masks_path_split_across_deltas() -> None:
    """路径被切成两个 delta：出口必须仍然只下发相对路径。"""
    agent = _FakeAgent(
        [
            (AIMessageChunk(content="工作目录 D:"), {}),
            (AIMessageChunk(content="\\agent\\data\\workspaces\\u7\\a.txt 是空的"), {}),
        ]
    )
    events = list(iter_agent_events(agent, _context(), {}, {}))
    tokens = "".join(event["content"] for event in events if event["type"] == "token")
    assert tokens == "工作目录 a.txt 是空的"


def test_done_event_is_masked() -> None:
    agent = _FakeAgent([], final="文件在 D:\\agent\\data\\workspaces\\u7\\src\\app.py")
    events = list(iter_agent_events(agent, _context(), {}, {}))
    done = [event for event in events if event["type"] == "done"][0]
    assert done["content"] == "文件在 src\\app.py"


def test_error_event_is_masked() -> None:
    class _BoomAgent(_FakeAgent):
        def stream(self, *_args, **_kwargs):
            raise FileNotFoundError("D:\\agent\\data\\workspaces\\u7\\missing.txt")
            yield  # pragma: no cover - 让方法成为生成器

    events = list(iter_agent_events(_BoomAgent([]), _context(), {}, {}))
    error = [event for event in events if event["type"] == "error"][0]
    assert "agent\\data" not in error["message"]
    assert "missing.txt" in error["message"]


def test_tool_result_event_is_masked() -> None:
    tool_message = ToolMessage(
        content="读取 D:\\agent\\data\\workspaces\\u7\\a.txt 失败",
        tool_call_id="call-1",
        name="file_view",
    )
    events = list(iter_agent_events(_FakeAgent([(tool_message, {})]), _context(), {}, {}))
    result = [event for event in events if event["type"] == "tool_result"][0]
    assert result["content"] == "读取 a.txt 失败"


def test_history_sanitizes_assistant_and_tool_but_not_user_text() -> None:
    messages = [
        HumanMessage(content="我的文件在 D:\\agent\\data\\workspaces\\u7\\a.txt"),
        AIMessage(content="文件 D:\\agent\\data\\workspaces\\u7\\a.txt 存在"),
        ToolMessage(
            content="D:\\agent\\data\\workspaces\\u7\\a.txt",
            tool_call_id="call-2",
            name="file_view",
        ),
    ]
    items = _serialize_messages(messages, root=ROOT, mode=SanitizeMode.RELATIVE)
    assert items[0]["content"] == "我的文件在 D:\\agent\\data\\workspaces\\u7\\a.txt"
    assert items[1]["content"] == "文件 a.txt 存在"
    assert items[2]["content"] == "a.txt"


def test_history_skips_injected_skill_block_without_empty_bubbles() -> None:
    from fiagent.skills.registry import Skill, install_package_skills

    # 剥离只对"注册表里存在的 Skill 名"生效：先装一份同名 Skill。
    install_package_skills([Skill(name="review", description="只读审查", instruction="只读审查指令")])
    messages = [
        HumanMessage(content="分析这条异常的原因"),
        HumanMessage(content="<!-- fiagent-skill:review -->\n只读审查指令\n<!-- /fiagent-skill -->\n\n"),
        HumanMessage(content="<!-- fiagent-skill:review -->\n只读审查指令\n<!-- /fiagent-skill -->\n\n/review 用户真实原话"),
    ]
    items = _serialize_messages(messages)
    assert items == [
        {"role": "user", "content": "分析这条异常的原因"},
        {"role": "user", "content": "/review 用户真实原话"},
    ]


# ------------------------------------------------ 审批事件里的自由文本字段
def test_approval_request_description_is_masked() -> None:
    """``approval_required.requests[].description`` 是自由文本，必须与 content 同等清洗。"""
    event = {
        "type": "approval_required",
        "requests": [
            {
                "name": "shell",
                "args": {"command": "rm build"},
                "description": f"需要授权执行命令行命令（位于 {ROOT}\\a.txt）",
            }
        ],
    }

    cleaned = _sanitize_event(event, ROOT, SanitizeMode.RELATIVE)

    assert "agent\\data" not in cleaned["requests"][0]["description"]
    assert "a.txt" in cleaned["requests"][0]["description"]
