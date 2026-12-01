"""节点缓存可观测（M5）验证。

覆盖：包装后端的命中/未命中计数、日志级别、线程安全、异步入口、
失效委托，以及用生产路径的 ``ObservedCache`` 重跑缓存四项验收条件
（相同输入命中、输入变化重跑、TTL 过期重跑、含 interrupt 节点仍中断）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.cache.memory import InMemoryCache
from langgraph.types import Command

from fiagent.guardrails.approval import build_decisions
from fiagent.session.cache import build_cache
from fiagent.session.cache_observability import CacheStats, ObservedCache
from fiagent.config import Settings
from fiagent.orchestration.graph import NODE_APPROVAL, build_graph
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer
from server.models import ModelRegistry
from tests.support import ScriptedChatModel

DANGEROUS = "rmdir /s /q build"
NS = ("__pregel_ns_writes", "probe", "model")


def _settings(tmp_path: Path, **overrides) -> Settings:
    overrides.setdefault("checkpointer_type", "memory")
    overrides.setdefault("checkpointer_type", "none")
    overrides.setdefault("cache_enabled", True)
    overrides.setdefault("cache_backend", "memory")
    return Settings(_env_file=None, workspace_root=tmp_path, **overrides)


def _payload(text: str = "问题") -> dict:
    return {"messages": [HumanMessage(content=text)]}


def _context(settings: Settings, thread_id: str = "t-obs") -> RuntimeContext:
    return RuntimeContext(settings=settings, thread_id=thread_id)


# ------------------------------------------------------------------ 包装与计数


def test_build_cache_wraps_both_backends(tmp_path: Path) -> None:
    memory_cache = build_cache(_settings(tmp_path))
    assert isinstance(memory_cache, ObservedCache)
    assert isinstance(memory_cache.backend, InMemoryCache)

    sqlite_cache = build_cache(
        _settings(tmp_path, cache_backend="sqlite", cache_path=tmp_path / "c.sqlite")
    )
    assert isinstance(sqlite_cache, ObservedCache)
    assert type(sqlite_cache.backend).__name__ == "SqliteCache"

    assert build_cache(_settings(tmp_path, cache_enabled=False)) is None


def test_hit_miss_counters_and_logs_on_real_graph(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="fiagent.session.cache_observability")
    settings = _settings(tmp_path)
    cache = build_cache(settings)
    assert isinstance(cache, ObservedCache)
    model = ScriptedChatModel(script=[AIMessage(content="答")])
    graph = build_graph(settings, model=model, cache=cache)

    first = graph.invoke(_payload(), context=_context(settings))
    after_first = cache.stats()
    assert after_first.hits == 0
    assert after_first.misses == 1
    assert after_first.per_node == {"model": {"hit": 0, "miss": 1}}

    second = graph.invoke(_payload(), context=_context(settings))
    after_second = cache.stats()
    assert after_second.hits == 1
    assert after_second.misses == 1
    assert after_second.lookups == 2
    assert after_second.hit_rate == 0.5
    assert after_second.get_calls == 2
    assert after_second.sets == 1
    assert len(model.seen_messages) == 1
    assert first["messages"][-1].content == second["messages"][-1].content == "答"

    messages = [record.getMessage() for record in caplog.records]
    assert any("节点缓存 miss node=model" in item for item in messages)
    assert any("节点缓存 hit node=model" in item for item in messages)
    assert any("节点缓存查询 hits=1 misses=0" in item for item in messages)


def test_log_summary_and_automatic_summary(caplog) -> None:
    caplog.set_level(logging.INFO, logger="fiagent.session.cache_observability")
    cache = ObservedCache(InMemoryCache(), summary_every=2)
    keys = ((NS, "k"),)

    cache.get(keys)
    assert not any("累计统计" in r.getMessage() for r in caplog.records)
    cache.get(keys)
    assert any("累计统计" in r.getMessage() for r in caplog.records)

    snapshot = cache.log_summary()
    assert snapshot.get_calls == 2
    assert sum("累计统计" in r.getMessage() for r in caplog.records) == 2


def test_cache_stats_defaults_and_snapshot_independence() -> None:
    assert CacheStats(0, 0, 0, 0, 0, {}).hit_rate == 0.0

    cache = ObservedCache(InMemoryCache(), summary_every=0)
    cache.get(((NS, "k"),))
    snapshot = cache.stats()
    snapshot.per_node["model"]["miss"] = 999
    assert cache.stats().per_node["model"]["miss"] == 1


# ------------------------------------------------------------------ 线程安全


def test_thread_safe_get_counters() -> None:
    cache = ObservedCache(InMemoryCache(), summary_every=0)
    keys = tuple((NS, f"k-{index}") for index in range(5))
    workers, rounds = 8, 50
    total_calls = workers * rounds

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda _: cache.get(keys), range(total_calls)))

    stats = cache.stats()
    assert stats.get_calls == total_calls
    assert stats.lookups == total_calls * len(keys)
    assert stats.misses == stats.lookups
    assert stats.hits == 0
    assert stats.per_node["model"]["miss"] == stats.lookups


def test_thread_safe_set_and_clear_counters() -> None:
    cache = ObservedCache(InMemoryCache(), summary_every=0)
    pairs = {(NS, f"k-{index}"): ("v", None) for index in range(10)}
    set_calls, clear_calls = 40, 10

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: cache.set(pairs), range(set_calls)))
        list(pool.map(lambda _: cache.clear(), range(clear_calls)))

    stats = cache.stats()
    assert stats.sets == set_calls * len(pairs)
    assert stats.clears == clear_calls


def test_async_paths_share_counters() -> None:
    cache = ObservedCache(InMemoryCache(), summary_every=0)
    key = (NS, "k")

    async def scenario() -> None:
        await cache.aset({key: ("v", None)})
        await cache.aget((key,))
        await cache.aget(((NS, "missing"),))
        await cache.aclear()

    asyncio.run(scenario())
    stats = cache.stats()
    assert stats.sets == 1
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.get_calls == 2
    assert stats.clears == 1


# ------------------------------------------------------------------ 失效与重置


def test_clear_delegates_and_reset_keeps_entries() -> None:
    cache = ObservedCache(InMemoryCache(), summary_every=0)
    key = (NS, "k")
    cache.set({key: ("v", None)})
    assert cache.get((key,)) == {key: "v"}

    cache.clear()
    assert cache.backend.get((key,)) == {}
    assert cache.stats().clears == 1
    assert cache.stats().hits == 1

    cache.set({key: ("v2", None)})
    cache.reset_stats()
    assert cache.stats().lookups == 0
    assert cache.stats().clears == 0
    assert cache.stats().per_node == {}
    assert cache.get((key,)) == {key: "v2"}
    assert cache.stats().hits == 1


def test_registry_evict_clears_wrapped_backend(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    cache = build_cache(settings)
    assert isinstance(cache, ObservedCache)
    key = (NS, "k")
    cache.set({key: ("v", None)})

    registry = ModelRegistry(settings, builder=lambda _: object())
    registry._caches[("u1", "m1")] = cache
    registry._agents[("u1", "m1")] = object()
    registry.evict("u1", "m1")

    assert cache.backend.get((key,)) == {}
    assert cache.stats().clears == 1
    assert ("u1", "m1") not in registry._caches


# ------------------------------------------------------------------ 四项验收回归


def test_observed_cache_preserves_input_change_and_ttl_expiry(tmp_path: Path) -> None:
    settings = _settings(tmp_path, cache_ttl_seconds=1)
    cache = build_cache(settings)
    model = ScriptedChatModel(
        script=[AIMessage(content="答一"), AIMessage(content="答二"), AIMessage(content="答三")]
    )
    graph = build_graph(settings, model=model, cache=cache)

    first = graph.invoke(_payload("A"), context=_context(settings))
    assert len(model.seen_messages) == 1
    cached = graph.invoke(_payload("A"), context=_context(settings))
    assert len(model.seen_messages) == 1
    second = graph.invoke(_payload("B"), context=_context(settings))
    assert len(model.seen_messages) == 2
    # InMemoryCache 按 wall-clock 判过期，等待窗口需大于 1 秒 TTL。
    time.sleep(1.2)
    third = graph.invoke(_payload("A"), context=_context(settings))
    assert len(model.seen_messages) == 3

    assert first["messages"][-1].content == "答一"
    assert cached["messages"][-1].content == "答一"
    assert second["messages"][-1].content == "答二"
    assert third["messages"][-1].content == "答三"
    assert cache.stats().hits == 1
    assert cache.stats().misses == 3
    assert cache.stats().sets == 3


def test_observed_cache_does_not_bypass_interrupt(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("x", encoding="utf-8")

    settings = _settings(tmp_path, tool_enable_shell=True, checkpointer_type="memory")
    cache = build_cache(settings)
    model = ScriptedChatModel(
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
    graph = build_graph(
        settings,
        model=model,
        checkpointer=build_checkpointer(settings),
        cache=cache,
    )
    context = RuntimeContext(settings=settings, thread_id="t-obs-hitl")
    config = {"configurable": context.configurable()}

    result = graph.invoke(_payload("删掉 build 目录"), config=config, context=context)
    assert result.get("__interrupt__"), "含 interrupt 的节点必须仍能中断"
    assert graph.builder.nodes[NODE_APPROVAL].cache_policy is None
    assert build.exists(), "中断时工具不得执行"

    graph.invoke(Command(resume=build_decisions([True])), config=config, context=context)
    assert not build.exists(), "批准后工具应正常执行"
    assert cache.stats().get_calls >= 1
