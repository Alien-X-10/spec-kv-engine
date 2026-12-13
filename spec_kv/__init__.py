from __future__ import annotations

from _spec_kv_cpp import PagedBlockManager, SequenceKVState

__all__ = [
    "PagedBlockManager",
    "SequenceKVState",
    "PagedKVCache",
    "Int8KVCachePool",
    "pack_block_tables",
    "ContinuousBatchScheduler",
    "RequestState",
    "RequestStatus",
    "SchedulerMetrics",
]


def __getattr__(name: str):
    if name in ("PagedKVCache", "Int8KVCachePool", "pack_block_tables"):
        from . import kv_cache

        return getattr(kv_cache, name)
    if name in ("ContinuousBatchScheduler", "RequestState", "RequestStatus", "SchedulerMetrics"):
        from . import scheduler

        return getattr(scheduler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
