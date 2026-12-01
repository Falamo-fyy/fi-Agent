"""节点缓存的可观测包装：命中统计与日志。

与 :mod:`fiagent.session.cache` 的分工：本模块只负责“读 / 写经过时记什么”，
不关心缓存键怎么构造、后端用哪个。因此它依赖的只有 ``BaseCache`` 协议，
任何满足该协议的后端都能被包装（含未来新增的后端）。

计数口径见 :class:`ObservedCache` 的类文档。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.cache.base import BaseCache, FullKey, Namespace

__all__ = ["SUMMARY_EVERY", "CacheStats", "ObservedCache"]

log = logging.getLogger(__name__)

# 每 N 次 get 输出一条 INFO 累计汇总；0 表示关闭自动汇总。
SUMMARY_EVERY = 100


@dataclass(frozen=True)
class CacheStats:
    """缓存观测快照，字段含义见 :class:`ObservedCache` 的计数口径说明。"""

    hits: int
    misses: int
    get_calls: int
    sets: int
    clears: int
    per_node: dict[str, dict[str, int]]

    @property
    def lookups(self) -> int:
        """被查询的 key 总数。"""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """命中率；尚无查询时返回 0.0。"""
        total = self.lookups
        return self.hits / total if total else 0.0

    def __str__(self) -> str:
        return (
            f"hits={self.hits} misses={self.misses} lookups={self.lookups} "
            f"hit_rate={self.hit_rate:.1%} get_calls={self.get_calls} "
            f"sets={self.sets} clears={self.clears} per_node={self.per_node}"
        )


def _node_label(key: FullKey) -> str:
    """从缓存命名空间提取节点名，仅用于日志与分组统计。

    ``langgraph 1.2.20`` 的写缓存命名空间形如
    ``(CACHE_NS_WRITES, identifier(proc), name)``，末位为节点名。该结构属于上游
    内部实现，版本升级后**不确定**是否保持；验证方法：打印 ``key[0]`` 并与
    ``graph.builder.nodes`` 的节点名逐一比对。日志同时输出完整键前缀以便追溯。
    """
    ns = key[0]
    return str(ns[-1]) if ns else "unknown"


def _short_key(key: FullKey) -> str:
    """日志只打印键前缀，避免 64 字符摘要占满输出。"""
    return str(key[1])[:12]


class ObservedCache(BaseCache[Any]):
    """包装任意 ``BaseCache``，提供线程安全的命中统计与日志。

    计数口径：

    * ``get`` 是批量查询，``hits`` / ``misses`` 按**被查询的 key 数**累加
      （返回字典含该 key 即命中），不是按 ``get`` 调用次数；
    * ``get_calls`` 为 ``get`` 调用次数，``sets`` 为写入条目数，
      ``clears`` 为 ``clear`` 调用次数；
    * ``per_node`` 按命名空间末位分组；
    * 统计为累计值，``clear()`` 只清空后端数据、不重置计数，需要重置时显式
      调用 :meth:`reset_stats`。

    所有后端 I/O 委托给被包装实例；锁只保护计数器，不串行化后端读写。
    同步与异步入口共用同一套计数逻辑。
    """

    def __init__(
        self,
        backend: BaseCache[Any],
        *,
        logger: logging.Logger | None = None,
        summary_every: int = SUMMARY_EVERY,
    ) -> None:
        super().__init__(serde=backend.serde)
        self._backend = backend
        self._log = logger or log
        self._summary_every = summary_every
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._get_calls = 0
        self._sets = 0
        self._clears = 0
        self._per_node: dict[str, dict[str, int]] = {}
        self._log.info(
            "节点缓存观测已启用 backend=%s summary_every=%d",
            type(backend).__name__,
            summary_every,
        )

    @property
    def backend(self) -> BaseCache[Any]:
        """被包装的实际后端，供诊断与测试使用。"""
        return self._backend

    def _snapshot_locked(self) -> CacheStats:
        """调用方必须持有 ``self._lock``。"""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            get_calls=self._get_calls,
            sets=self._sets,
            clears=self._clears,
            per_node={node: dict(bucket) for node, bucket in self._per_node.items()},
        )

    def _observe_get(
        self, keys: Sequence[FullKey], values: dict[FullKey, Any]
    ) -> tuple[int, int, CacheStats | None]:
        """累加本次查询的命中数，返回是否到达自动汇总点。"""
        hits = sum(1 for key in keys if key in values)
        misses = len(keys) - hits
        with self._lock:
            self._hits += hits
            self._misses += misses
            self._get_calls += 1
            for key in keys:
                node = _node_label(key)
                bucket = self._per_node.setdefault(node, {"hit": 0, "miss": 0})
                bucket["hit" if key in values else "miss"] += 1
            summary = (
                self._snapshot_locked()
                if self._summary_every > 0 and self._get_calls % self._summary_every == 0
                else None
            )
        return hits, misses, summary

    def _emit_get_logs(
        self,
        keys: Sequence[FullKey],
        values: dict[FullKey, Any],
        hits: int,
        misses: int,
        summary: CacheStats | None,
    ) -> None:
        """明细走 DEBUG，单次查询结果与累计汇总走 INFO。"""
        for key in keys:
            status = "hit" if key in values else "miss"
            self._log.debug(
                "节点缓存 %s node=%s key=%s", status, _node_label(key), _short_key(key)
            )
        total = hits + misses
        self._log.info(
            "节点缓存查询 hits=%d misses=%d hit_rate=%.1f%%",
            hits,
            misses,
            (hits / total * 100) if total else 0.0,
        )
        if summary is not None:
            self._log.info("节点缓存累计统计 %s", summary)

    def get(self, keys: Sequence[FullKey]) -> dict[FullKey, Any]:
        values = self._backend.get(keys)
        hits, misses, summary = self._observe_get(keys, values)
        self._emit_get_logs(keys, values, hits, misses, summary)
        return values

    async def aget(self, keys: Sequence[FullKey]) -> dict[FullKey, Any]:
        values = await self._backend.aget(keys)
        hits, misses, summary = self._observe_get(keys, values)
        self._emit_get_logs(keys, values, hits, misses, summary)
        return values

    def set(self, pairs: Mapping[FullKey, tuple[Any, int | None]]) -> None:
        self._backend.set(pairs)
        with self._lock:
            self._sets += len(pairs)

    async def aset(self, pairs: Mapping[FullKey, tuple[Any, int | None]]) -> None:
        await self._backend.aset(pairs)
        with self._lock:
            self._sets += len(pairs)

    def clear(self, namespaces: Sequence[Namespace] | None = None) -> None:
        self._backend.clear(namespaces)
        with self._lock:
            self._clears += 1

    async def aclear(self, namespaces: Sequence[Namespace] | None = None) -> None:
        await self._backend.aclear(namespaces)
        with self._lock:
            self._clears += 1

    def stats(self) -> CacheStats:
        """返回计数快照（深拷贝 ``per_node``，调用方修改不影响内部状态）。"""
        with self._lock:
            return self._snapshot_locked()

    def log_summary(self) -> CacheStats:
        """显式输出一条 INFO 累计汇总并返回快照。"""
        snapshot = self.stats()
        self._log.info("节点缓存累计统计 %s", snapshot)
        return snapshot

    def reset_stats(self) -> None:
        """只重置计数器，不清空后端条目。"""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._get_calls = 0
            self._sets = 0
            self._clears = 0
            self._per_node.clear()
