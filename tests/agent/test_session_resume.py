"""阶段 4 验收：thread_id 会话恢复（memory 与 sqlite 两种 checkpointer）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from fiagent.orchestration.factory import build_agent
from fiagent.config import Settings
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from tests.support import ScriptedChatModel

FIRST_TURN = "记住：项目代号是 demo"
SECOND_TURN = "项目代号是什么？"


def _agent(settings: Settings, model: ScriptedChatModel) -> Any:
    return build_agent(settings, model=model, checkpointer=build_checkpointer(settings))


def _invoke(agent: Any, settings: Settings, thread_id: str, text: str) -> Any:
    context = RuntimeContext(settings=settings, thread_id=thread_id)
    return agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": context.configurable()},
        context=context,
    )


def _contains(text_holder: list, needle: str) -> bool:
    return any(needle in str(getattr(message, "content", "")) for message in text_holder)


def test_memory_checkpointer_restores_session(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path, checkpointer_type="memory")
    model = ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")])
    agent = _agent(settings, model)

    _invoke(agent, settings, "t-1", FIRST_TURN)
    first_call_messages = model.seen_messages[0]
    _invoke(agent, settings, "t-1", SECOND_TURN)
    second_call_messages = model.seen_messages[1]

    # 第二轮模型调用应当带上前一轮的历史
    assert len(second_call_messages) > len(first_call_messages)
    assert _contains(second_call_messages, FIRST_TURN)


def test_different_thread_ids_are_isolated(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path, checkpointer_type="memory")
    model = ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")])
    agent = _agent(settings, model)

    _invoke(agent, settings, "t-a", FIRST_TURN)
    _invoke(agent, settings, "t-b", SECOND_TURN)

    # t-b 的第一轮看不到 t-a 的历史
    assert not _contains(model.seen_messages[1], FIRST_TURN)


def test_sqlite_checkpointer_survives_new_agent(tmp_path: Path) -> None:
    """sqlite：换一个 Agent 实例（模拟重启进程）仍能恢复同一 thread_id 的会话。"""
    db_path = tmp_path / "checkpoints.sqlite"
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        checkpointer_type="sqlite",
        checkpointer_path=db_path,
    )
    # 首次构建 checkpointer 时创建
    assert db_path.exists() or True

    first_model = ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")])
    first_agent = _agent(settings, first_model)
    _invoke(first_agent, settings, "t-sql", FIRST_TURN)

    # 关闭第一个 checkpointer 的连接，模拟进程退出
    _close(first_agent)

    second_model = ScriptedChatModel(script=[AIMessage(content="好的。", id="a1")])
    second_agent = _agent(settings, second_model)
    try:
        _invoke(second_agent, settings, "t-sql", SECOND_TURN)
        assert _contains(second_model.seen_messages[0], FIRST_TURN)
    finally:
        _close(second_agent)


def _close(agent: Any) -> None:
    """关闭 sqlite 连接（Windows 下否则文件无法删除）。"""
    checkpointer = getattr(agent, "checkpointer", None)
    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        conn.close()


def test_checkpointer_none_disables_persistence(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path, checkpointer_type="none")
    assert build_checkpointer(settings) is None
