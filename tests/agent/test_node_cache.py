"""LangGraph 节点缓存验证。

覆盖四项验收条件：

1. 相同输入二次调用命中缓存，``model`` 节点不执行；
2. 输入变化 / TTL 过期后重新执行；
3. 含 ``interrupt()`` 的 ``approval`` 节点仍能正常中断，且在 ``model`` 命中缓存时
   也不会跳过人工授权；
4. 只有 ``model`` 节点允许缓存，其余节点保持无策略。

另覆盖缓存键维度、后端开关与 ``ModelRegistry`` 的失效联动。
"""

from __future__ import annotations

import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.cache.memory import InMemoryCache
from langgraph.types import Command

from fiagent.orchestration.factory import build_agent
from fiagent.guardrails.approval import build_decisions, extract_action_requests
from fiagent.session.cache import build_cache, build_cache_key_func
from fiagent.session.cache_observability import ObservedCache
from fiagent.config import Settings
from fiagent.orchestration.graph import NODE_APPROVAL, NODE_MODEL, NODE_PREPARE, NODE_TOOLS, build_graph
from fiagent.prompts.system import PROMPT_VERSION
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from server.models import ModelRegistry
from tests.support import ScriptedChatModel

DANGEROUS = "rmdir /s /q build"


def _settings(tmp_path: Path, **overrides) -> Settings:
    overrides.setdefault("checkpointer_type", "memory")
    overrides.setdefault("checkpointer_type", "none")
    return Settings(
        _env_file=None,
        workspace_root=tmp_path,
        **overrides,
    )


def _context(settings: Settings, thread_id: str = "t-cache") -> RuntimeContext:
    return RuntimeContext(settings=settings, thread_id=thread_id)


def _payload(text: str = "同一个问题") -> dict:
    return {"messages": [HumanMessage(content=text)]}


def _deleting_model() -> ScriptedChatModel:
    return ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "shell",
                        "args": {"command": DANGEROUS},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已完成。", id="a1"),
        ]
    )


# ------------------------------------------------------------------ 命中与重跑


def test_same_input_second_call_hits_cache(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="缓存答案")])
    graph = build_graph(settings, model=model, cache=InMemoryCache())
    context = _context(settings)

    first = graph.invoke(_payload(), context=context)
    second = graph.invoke(_payload(), context=context)

    assert first["messages"][-1].content == "缓存答案"
    assert second["messages"][-1].content == "缓存答案"
    assert len(model.seen_messages) == 1


def test_changed_input_reexecutes_model_node(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="第一答"), AIMessage(content="第二答")])
    graph = build_graph(settings, model=model, cache=InMemoryCache())
    context = _context(settings)

    first = graph.invoke(_payload("问题一"), context=context)
    second = graph.invoke(_payload("问题二"), context=context)

    assert first["messages"][-1].content == "第一答"
    assert second["messages"][-1].content == "第二答"
    assert len(model.seen_messages) == 2


def test_ttl_expiry_reexecutes_model_node(tmp_path: Path) -> None:
    settings = _settings(tmp_path, cache_ttl_seconds=1)
    model = ScriptedChatModel(script=[AIMessage(content="第一答"), AIMessage(content="第二答")])
    graph = build_graph(settings, model=model, cache=InMemoryCache())
    context = _context(settings)

    first = graph.invoke(_payload(), context=context)
    assert len(model.seen_messages) == 1
    # InMemoryCache 按 wall-clock 判过期，等待窗口需大于 1 秒 TTL。
    time.sleep(1.2)
    second = graph.invoke(_payload(), context=context)

    assert first["messages"][-1].content == "第一答"
    assert second["messages"][-1].content == "第二答"
    assert len(model.seen_messages) == 2


# ------------------------------------------------------------------ 安全边界


def test_only_model_node_has_cache_policy(tmp_path: Path) -> None:
    graph = build_graph(
        _settings(tmp_path),
        model=ScriptedChatModel(script=[]),
        cache=InMemoryCache(),
    )
    nodes = graph.builder.nodes

    assert nodes[NODE_MODEL].cache_policy is not None
    assert nodes[NODE_MODEL].cache_policy.ttl == 300
    for name in (NODE_APPROVAL, NODE_TOOLS, NODE_PREPARE):
        assert nodes[name].cache_policy is None, f"{name} 不得启用缓存"


def test_interrupt_node_still_interrupts_when_model_cache_hits(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path, tool_enable_shell=True, checkpointer_type="memory")
    cache = InMemoryCache()
    context = RuntimeContext(settings=settings, thread_id="t-hitl")
    config = {"configurable": context.configurable()}

    first_model = _deleting_model()
    first_graph = build_graph(
        settings,
        model=first_model,
        checkpointer=build_checkpointer(settings),
        cache=cache,
    )
    result = first_graph.invoke(_payload("删掉 build 目录"), config=config, context=context)

    interrupts = result.get("__interrupt__")
    assert interrupts, "含 interrupt 的 approval 节点必须产生人工授权中断"
    requests = extract_action_requests(interrupts)
    assert requests and requests[0]["args"]["command"] == DANGEROUS
    assert build.exists(), "中断时工具不得执行"
    assert first_graph.builder.nodes[NODE_APPROVAL].cache_policy is None

    first_graph.invoke(Command(resume=build_decisions([True])), config=config, context=context)
    assert not build.exists(), "批准后工具应正常执行"

    # 复用同一缓存后端 + 全新 checkpointer + 相同 thread_id 与输入：
    # model 节点会命中缓存，approval 仍必须中断。
    second_build = tmp_path / "build"
    second_build.mkdir()
    second_model = _deleting_model()
    second_graph = build_graph(
        settings,
        model=second_model,
        checkpointer=build_checkpointer(settings),
        cache=cache,
    )
    second_context = RuntimeContext(settings=settings, thread_id="t-hitl")
    second_config = {"configurable": second_context.configurable()}
    second_result = second_graph.invoke(
        _payload("删掉 build 目录"), config=second_config, context=second_context
    )

    assert len(second_model.seen_messages) == 0, "model 节点应命中缓存而不执行"
    assert second_result.get("__interrupt__"), "即使 model 命中缓存，人工授权也不得被跳过"
    assert second_build.exists(), "中断时工具不得执行"


def test_without_cache_backend_behaviour_is_unchanged(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = ScriptedChatModel(script=[AIMessage(content="答")])
    graph = build_graph(settings, model=model)

    assert all(spec.cache_policy is None for spec in graph.builder.nodes.values())
    graph.invoke(_payload(), context=_context(settings))
    graph.invoke(_payload(), context=_context(settings))
    assert len(model.seen_messages) == 2


# ------------------------------------------------------------------ 缓存键


def _key_state(text: str = "hi") -> dict:
    return {
        "messages": [HumanMessage(content=text)],
        "system_prompt": "p",
        "visible_tools": ["file_view"],
        "recovered_from": None,
    }


def test_cache_key_ignores_unstable_message_metadata(tmp_path: Path) -> None:
    key = build_cache_key_func(model_id="openai:gpt-4o-mini", temperature=0.0)
    base = _key_state()
    unstable = {
        **base,
        "messages": [
            HumanMessage(
                content="hi",
                id="id-changed",
                response_metadata={"timestamp": "2026-11-11"},
            )
        ],
        "recovered_from": NODE_MODEL,
    }

    assert key(base) == key(unstable)
    assert len(key(base)) == 64


def test_cache_key_varies_by_model_prompt_tools_and_messages() -> None:
    key = build_cache_key_func(model_id="m1", temperature=0.0)
    base = _key_state()

    assert key(base) != build_cache_key_func(model_id="m2", temperature=0.0)(base)
    assert key(base) != build_cache_key_func(model_id="m1", temperature=0.7)(base)
    assert key(base) != build_cache_key_func(model_id="m1", temperature=0.0, prompt_version="other")(base)
    assert key(base) != key(_key_state("other"))
    assert key(base) != key({**base, "system_prompt": "p2"})
    assert key(base) != key({**base, "visible_tools": ["shell"]})


def test_prompt_version_is_content_derived() -> None:
    assert PROMPT_VERSION
    assert len(PROMPT_VERSION) == 16
    assert build_cache_key_func(
        model_id="m1", temperature=0.0, prompt_version=PROMPT_VERSION
    )(_key_state()) == build_cache_key_func(model_id="m1", temperature=0.0)(_key_state())


# ------------------------------------------------------------------ 后端与失效


def test_build_cache_disabled_by_default(tmp_path: Path) -> None:
    assert build_cache(_settings(tmp_path)) is None


def test_build_cache_memory_backend(tmp_path: Path) -> None:
    settings = _settings(tmp_path, cache_enabled=True, cache_backend="memory")
    cache = build_cache(settings)
    # M5 起工厂返回可观测包装，实际后端仍在 memory。
    assert isinstance(cache, ObservedCache)
    assert isinstance(cache.backend, InMemoryCache)


def test_build_cache_sqlite_isolates_principal_and_model(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        cache_enabled=True,
        cache_backend="sqlite",
        cache_path=tmp_path / "cache.sqlite",
    )
    build_cache(settings, principal="u1", model_id="m1")
    build_cache(settings, principal="u2", model_id="m1")
    build_cache(settings, principal="u1", model_id="m2")
    build_cache(settings, principal="u1", model_id="m1")

    files = sorted(item.name for item in tmp_path.glob("cache-*.sqlite"))
    assert len(files) == 3


def test_evict_clears_matching_cache_and_evict_all_clears_every_cache(tmp_path: Path) -> None:
    cleared: list[str] = []

    class FakeCache:
        def __init__(self, label: str) -> None:
            self.label = label

        def clear(self) -> None:
            cleared.append(self.label)

    registry = ModelRegistry(_settings(tmp_path), builder=lambda _: object())
    registry._caches[("u1", "m1")] = FakeCache("one")
    registry._caches[("u2", "m1")] = FakeCache("two")
    registry._agents[("u1", "m1")] = object()

    registry.evict("u1", "m1")
    assert cleared == ["one"]
    assert ("u1", "m1") not in registry._caches

    registry.evict_all()
    assert cleared == ["one", "two"]
    assert registry._caches == {}
