from __future__ import annotations

__all__ = [
    "kv_write_int8",
    "paged_attention_int8",
]


def __getattr__(name: str):
    if name == "kv_write_int8":
        from .kv_write_int8 import kv_write_int8

        return kv_write_int8
    if name == "paged_attention_int8":
        from .paged_attn_int8 import paged_attention_int8

        return paged_attention_int8
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
