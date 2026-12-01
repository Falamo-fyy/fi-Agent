"""ask_user 提问链路测试：纯逻辑、两条编排链路、Web 端点与错序保护。

覆盖的关键约束：

* 问题定义由模型生成、答案由浏览器提交，服务端独立校验一次；
* 挂起发生在**工具执行前**，恢复后同批其它工具只执行一次；
* ``ToolMessage`` 与 ``tool_call`` 严格配对，模型能读到答案并继续输出；
* 提问与审批的恢复值结构不同，端点必须拒绝错序请求。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

import fiagent.tools as tools_module
from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.graph import build_graph
from fiagent.orchestration.tool_policy import select_visible_tools
from fiagent.prompts.system import build_system_prompt
from fiagent.questions import (
    QuestionValidationError,
    build_answers_resume,
    build_question_payload,
    extract_question_requests,
    first_interrupt_is_question,
    format_answers,
    normalize_questions,
)
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from server.runner import answer_input, iter_agent_events, pending_question_requests
from tests.support import ScriptedChatModel
from tests.server.test_server_api import _client, _new_thread, _parse_sse

ASK_ARGS: dict[str, Any] = {
    "purpose": "补全查询参数",
    "questions": [
        {
            "question": "查询哪个环境？",
            "options": [
                {"value": "test", "label": "测试环境"},
                {"value": "uat", "label": "预发环境"},
            ],
        },
        {
            "question": "订单号是什么？",
            "options": [],
            "required": True,
        },
    ],
}


def _call(call_id: str = "q1") -> dict[str, Any]:
    return {"name": "ask_user", "args": ASK_ARGS, "id": call_id, "type": "tool_call"}


def _model(call_id: str = "q1", final: str = "已按答案完成。") -> ScriptedChatModel:
    return ScriptedChatModel(
        script=[AIMessage(content="", tool_calls=[_call(call_id)]), AIMessage(content=final, id="a2")]
    )


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="memory",
        tool_enable_shell=False,
        **overrides,
    )


def _run(agent: Any, context: RuntimeContext, inputs: Any) -> list[dict[str, Any]]:
    return list(
        iter_agent_events(agent, context, {"configurable": context.configurable()}, inputs)
    )


def _answer_payload(requests: list[dict[str, Any]], *, skipped: bool = False) -> dict[str, Any]:
    questions = [question for request in requests for question in request["questions"]]
    if skipped:
        return {"skipped": True, "answers": []}
    return {
        "skipped": False,
        "answers": [
            {"question_id": questions[0]["id"], "selected": ["uat"], "custom": ""},
            {"question_id": questions[1]["id"], "selected": [], "custom": "ORD-123"},
        ],
    }


# ------------------------------------------------------------------ 纯逻辑
def test_normalize_questions_applies_defaults_and_ids() -> None:
    questions = normalize_questions(ASK_ARGS, "call-1")
    assert [item["id"] for item in questions] == ["call-1-1", "call-1-2"]
    assert questions[0]["allow_custom"] is True
    assert questions[0]["multi_select"] is False
    assert questions[1]["options"] == []
    assert questions[1]["required"] is True


def test_normalize_questions_rejects_bad_definitions() -> None:
    with pytest.raises(QuestionValidationError):
        normalize_questions({"questions": []}, "c1")
    with pytest.raises(QuestionValidationError):
        normalize_questions({"questions": [{"question": ""}]}, "c1")
    with pytest.raises(QuestionValidationError):
        normalize_questions(
            {"questions": [{"question": "选一个", "options": [{"value": "a"}, {"value": "a"}]}]},
            "c1",
        )
    with pytest.raises(QuestionValidationError):
        normalize_questions({"questions": [{"question": "x"}] * 7}, "c1")


def test_answer_validation_rejects_unknown_option_and_missing_required() -> None:
    payload = build_question_payload([{"tool_call_id": "c1", "args": ASK_ARGS}])
    requests = extract_question_requests(payload)
    first_id = requests[0]["questions"][0]["id"]

    with pytest.raises(QuestionValidationError, match="不在该问题的候选项中"):
        build_answers_resume(
            requests,
            {"answers": [{"question_id": first_id, "selected": ["prod"]}]},
        )
    with pytest.raises(QuestionValidationError, match="未作答"):
        build_answers_resume(
            requests,
            {"answers": [{"question_id": first_id, "selected": ["uat"]}]},
        )
    with pytest.raises(QuestionValidationError):
        build_answers_resume(requests, {"answers": [{"question_id": "unknown", "selected": []}]})


def test_question_ids_stay_unique_when_call_ids_share_prefix() -> None:
    """长 tool_call_id 共享 32 字符前缀时，同一次挂起的问题 id 仍要唯一。

    否则前端草稿按 id 建表会互相覆盖，服务端答案也会被路由到错误的调用。
    """
    shared = "call_" + "x" * 40
    first_call = f"{shared}0001"
    second_call = f"{shared}0002"

    payload = build_question_payload(
        [
            {"tool_call_id": first_call, "args": ASK_ARGS},
            {"tool_call_id": second_call, "args": ASK_ARGS},
        ]
    )
    requests = extract_question_requests(payload)
    ids = [question["id"] for request in requests for question in request["questions"]]
    assert len(ids) == len(set(ids)) == 4

    resume = build_answers_resume(
        requests,
        {
            "skipped": False,
            "answers": [
                {"question_id": question["id"], "selected": [], "custom": f"答案-{question['id']}"}
                for request in requests
                for question in request["questions"]
            ],
        },
    )
    assert set(resume["answers"]) == {first_call, second_call}
    for request in requests:
        call_id = request["tool_call_id"]
        assert {item["question_id"] for item in resume["answers"][call_id]["answers"]} == {
            question["id"] for question in request["questions"]
        }


def test_answer_payload_groups_by_tool_call_and_formats_text() -> None:
    payload = build_question_payload([{"tool_call_id": "c1", "args": ASK_ARGS}])
    requests = extract_question_requests(payload)
    resume = build_answers_resume(requests, _answer_payload(requests))
    assert set(resume["answers"]) == {"c1"}
    text = format_answers(requests[0]["questions"], resume["answers"]["c1"])
    assert "uat（预发环境）" in text
    assert "ORD-123" in text
    assert "继续执行原任务" in text

    skipped = build_answers_resume(requests, {"skipped": True, "answers": []})
    assert "跳过" in format_answers(requests[0]["questions"], skipped["answers"]["c1"])


def test_first_interrupt_is_question_distinguishes_payloads() -> None:
    assert first_interrupt_is_question([SimpleNamespace(value={"question_requests": []})])
    assert not first_interrupt_is_question([SimpleNamespace(value={"action_requests": []})])
    assert not first_interrupt_is_question([])


def test_prompt_and_policy_keep_ask_user_available() -> None:
    settings = _settings(Path("."))
    assert "ask_user 使用边界" in build_system_prompt(settings)
    tools = tools_module.get_tools(settings)
    visible = select_visible_tools([HumanMessage(content="看一下 README")], tools)
    assert visible is not None
    assert "ask_user" in [item.name for item in visible]

    disabled = _settings(Path("."), tool_enable_ask_user=False)
    assert "ask_user" not in [item.name for item in tools_module.get_tools(disabled)]
    assert "ask_user 使用边界" not in build_system_prompt(disabled)


# ------------------------------------------------------------------ 编排链路
def test_graph_suspends_and_resumes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = _model()
    agent = build_graph(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-ask")
    config = {"configurable": context.configurable()}

    events = _run(agent, context, {"messages": [{"role": "user", "content": "帮我查订单"}]})
    assert events[-1]["type"] == "question_required"
    requests = events[-1]["requests"]
    assert requests[0]["purpose"] == "补全查询参数"

    history_requests = pending_question_requests(agent, config)
    assert history_requests == requests

    resumed = _run(agent, context, answer_input(history_requests, _answer_payload(history_requests)))
    assert resumed[0]["type"] == "tool_result"
    assert resumed[0]["name"] == "ask_user"
    assert "uat（预发环境）" in resumed[0]["content"]
    assert "ORD-123" in resumed[0]["content"]
    assert resumed[-1]["type"] == "done"
    assert resumed[-1]["content"] == "已按答案完成。"

    messages = agent.get_state(config).values["messages"]
    tool_results = [message for message in messages if message.type == "tool"]
    assert len(tool_results) == 1
    assert tool_results[0].tool_call_id == "q1"


def test_mixed_batch_executes_other_tool_exactly_once(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []

    @tool
    def echo(text: str) -> str:
        """回显一段文本。"""
        calls.append(text)
        return f"echo:{text}"

    monkeypatch.setitem(tools_module.TOOL_REGISTRY, "echo", echo)
    settings = _settings(tmp_path)
    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    _call(),
                    {"name": "echo", "args": {"text": "hi"}, "id": "e1", "type": "tool_call"},
                ],
            ),
            AIMessage(content="完成。", id="a2"),
        ]
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="t-mixed")
    config = {"configurable": context.configurable()}

    events = _run(agent, context, {"messages": [{"role": "user", "content": "继续"}]})
    assert events[-1]["type"] == "question_required"
    assert calls == [], "挂起时不应执行任何工具"

    requests = pending_question_requests(agent, config)
    resumed = _run(agent, context, answer_input(requests, _answer_payload(requests)))
    assert calls == ["hi"], "恢复后其它工具只能执行一次"
    assert any(event["type"] == "tool_result" and event["name"] == "echo" for event in resumed)


# ------------------------------------------------------------------ Web 端点
def test_web_answer_endpoint_and_history(tmp_path: Path) -> None:
    client = _client(tmp_path, _model(final="查询完成。"))
    thread_id = _new_thread(client)

    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "查订单"}) as response:
        events = _parse_sse("".join(response.iter_text()))
    assert events[-1]["type"] == "question_required"
    requests = events[-1]["requests"]

    history = client.get(f"/api/sessions/{thread_id}/messages").json()
    assert history["pending_questions"] == requests
    assert history["pending_approval"] == []

    # 提问挂起时审批端点必须拒绝错序恢复
    assert client.post(f"/api/sessions/{thread_id}/approval", json={"approved": True}).status_code == 409

    with client.stream(
        "POST",
        f"/api/sessions/{thread_id}/answer",
        json=_answer_payload(requests),
    ) as response:
        resumed = _parse_sse("".join(response.iter_text()))
    assert resumed[0]["type"] == "tool_result" and resumed[0]["name"] == "ask_user"
    assert "预发环境" in resumed[0]["content"]
    assert resumed[-1]["type"] == "done" and resumed[-1]["content"] == "查询完成。"

    assert client.post(f"/api/sessions/{thread_id}/answer", json={"answers": []}).status_code == 409


def test_web_answer_rejects_invalid_option_and_keeps_suspended(tmp_path: Path) -> None:
    client = _client(tmp_path, _model())
    thread_id = _new_thread(client)
    with client.stream("POST", "/api/chat", json={"thread_id": thread_id, "prompt": "查订单"}) as response:
        events = _parse_sse("".join(response.iter_text()))
    requests = events[-1]["requests"]

    bad = client.post(
        f"/api/sessions/{thread_id}/answer",
        json={"answers": [{"question_id": requests[0]["questions"][0]["id"], "selected": ["prod"]}]},
    )
    assert bad.status_code == 400
    assert client.get(f"/api/sessions/{thread_id}/messages").json()["pending_questions"] == requests

    with client.stream(
        "POST", f"/api/sessions/{thread_id}/answer", json=_answer_payload(requests, skipped=True)
    ) as response:
        resumed = _parse_sse("".join(response.iter_text()))
    assert "跳过" in resumed[0]["content"]
    assert resumed[-1]["type"] == "done"


def test_answer_without_pending_question_returns_409(tmp_path: Path) -> None:
    client = _client(tmp_path, ScriptedChatModel(script=[AIMessage(content="直接回答。")]))
    thread_id = _new_thread(client)
    assert client.post(f"/api/sessions/{thread_id}/answer", json={"answers": []}).status_code == 409
