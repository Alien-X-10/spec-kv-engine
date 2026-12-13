from __future__ import annotations

__all__ = [
    "kv_write_int8",
    "paged_attention_int8",
    "paged_causal_attention_int8",
]


def __getattr__(name: str):
    if name == "kv_write_int8":
        from .kv_write_int8 import kv_write_int8

        return kv_write_int8
    if name in ("paged_attention_int8", "paged_causal_attention_int8"):
        from . import paged_attn_int8

        return getattr(paged_attn_int8, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
