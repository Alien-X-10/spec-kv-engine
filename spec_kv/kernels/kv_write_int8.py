from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_symmetric_int8(x_fp32, eps: tl.constexpr):
    absmax = tl.max(tl.abs(x_fp32), axis=0)
    scale_fp32 = tl.maximum(absmax / 127.0, eps)
    scale_fp16 = scale_fp32.to(tl.float16)
    safe_scale = tl.maximum(scale_fp16.to(tl.float32), eps)
    scaled = tl.minimum(tl.maximum(x_fp32 / safe_scale, -127.0), 127.0)
    # Symmetric round-half-away-from-zero via integer truncation
    rounded = tl.where(scaled >= 0.0, scaled + 0.5, scaled - 0.5).to(tl.int32)
    q_int8 = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
    return q_int8, scale_fp16


@triton.jit
def _kv_write_int8_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scales_ptr,
    v_scales_ptr,
    slot_mapping_ptr,
    stride_k_tok,
    stride_k_head,
    stride_k_dim,
    stride_v_tok,
    stride_v_head,
    stride_v_dim,
    stride_kc_blk,
    stride_kc_head,
    stride_kc_off,
    stride_kc_dim,
    stride_vc_blk,
    stride_vc_head,
    stride_vc_off,
    stride_vc_dim,
    stride_ks_blk,
    stride_ks_head,
    stride_ks_off,
    stride_vs_blk,
    stride_vs_head,
    stride_vs_off,
    stride_slot,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_tok = tl.program_id(0).to(tl.int64)
    pid_head = tl.program_id(1).to(tl.int64)

    slot = tl.load(slot_mapping_ptr + pid_tok * stride_slot).to(tl.int64)
    if slot < 0:
        return

    phys_block = slot // BLOCK_SIZE
    offset = slot % BLOCK_SIZE

    offs_d = tl.arange(0, HEAD_DIM_PAD)
    d_mask = offs_d < HEAD_DIM

    k_in_ptrs = k_ptr + pid_tok * stride_k_tok + pid_head * stride_k_head + offs_d * stride_k_dim
    v_in_ptrs = v_ptr + pid_tok * stride_v_tok + pid_head * stride_v_head + offs_d * stride_v_dim

    k_fp32 = tl.load(k_in_ptrs, mask=d_mask, other=0.0).to(tl.float32)
    v_fp32 = tl.load(v_in_ptrs, mask=d_mask, other=0.0).to(tl.float32)

    k_q, k_scale = _quantize_symmetric_int8(k_fp32, EPS)
    v_q, v_scale = _quantize_symmetric_int8(v_fp32, EPS)

    k_out_ptrs = (
        k_cache_ptr
        + phys_block * stride_kc_blk
        + pid_head * stride_kc_head
        + offset * stride_kc_off
        + offs_d * stride_kc_dim
    )
    v_out_ptrs = (
        v_cache_ptr
        + phys_block * stride_vc_blk
        + pid_head * stride_vc_head
        + offset * stride_vc_off
        + offs_d * stride_vc_dim
    )

    tl.store(k_out_ptrs, k_q, mask=d_mask)
    tl.store(v_out_ptrs, v_q, mask=d_mask)

    ks_ptr = k_scales_ptr + phys_block * stride_ks_blk + pid_head * stride_ks_head + offset * stride_ks_off
    vs_ptr = v_scales_ptr + phys_block * stride_vs_blk + pid_head * stride_vs_head + offset * stride_vs_off
    tl.store(ks_ptr, k_scale)
    tl.store(vs_ptr, v_scale)


def kv_write_int8(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """Quantize FP16 K/V [num_tokens, num_kv_heads, head_dim] to INT8 and scatter into paged blocks."""
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D K/V tensors, got {k.shape} and {v.shape}")
    if k.shape != v.shape:
        raise ValueError(f"K and V shape mismatch: {k.shape} vs {v.shape}")
    if k.dtype != torch.float16 or v.dtype != torch.float16:
        raise TypeError(f"Expected float16 K/V, got {k.dtype} and {v.dtype}")

    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(f"Expected 4D K/V cache tensors, got {k_cache.shape} and {v_cache.shape}")
    if k_cache.shape != v_cache.shape:
        raise ValueError(f"k_cache and v_cache shape mismatch: {k_cache.shape} vs {v_cache.shape}")
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError(f"Expected int8 KV caches, got {k_cache.dtype} and {v_cache.dtype}")

    if k_scales.shape != k_cache.shape[:3] or v_scales.shape != v_cache.shape[:3]:
        raise ValueError(
            f"Scale shapes {k_scales.shape}, {v_scales.shape} must match cache prefix {k_cache.shape[:3]}"
        )
    if k_scales.dtype != torch.float16 or v_scales.dtype != torch.float16:
        raise TypeError(f"Expected float16 scales, got {k_scales.dtype} and {v_scales.dtype}")

    num_tokens, num_kv_heads, head_dim = k.shape
    _, cache_heads, block_size, cache_dim = k_cache.shape
    if num_kv_heads != cache_heads or head_dim != cache_dim:
        raise ValueError(
            f"K/V dims ({num_kv_heads}, {head_dim}) incompatible with cache ({cache_heads}, {cache_dim})"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != num_tokens:
        raise ValueError(f"slot_mapping must have shape ({num_tokens},), got {slot_mapping.shape}")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"slot_mapping must be int32 or int64, got {slot_mapping.dtype}")

    if num_tokens == 0:
        return

    head_dim_pad = triton.next_power_of_2(head_dim)
    grid = (num_tokens, num_kv_heads)

    _kv_write_int8_kernel[grid](
        k,
        v,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        slot_mapping,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        k_scales.stride(0),
        k_scales.stride(1),
        k_scales.stride(2),
        v_scales.stride(0),
        v_scales.stride(1),
        v_scales.stride(2),
        slot_mapping.stride(0),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        EPS=float(eps),
        num_warps=4,
    )
