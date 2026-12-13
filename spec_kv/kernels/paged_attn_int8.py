from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_int8_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scales_ptr,
    v_scales_ptr,
    block_tables_ptr,
    context_lens_ptr,
    out_ptr,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kc_b,
    stride_kc_h,
    stride_kc_o,
    stride_kc_d,
    stride_vc_b,
    stride_vc_h,
    stride_vc_o,
    stride_vc_d,
    stride_ks_b,
    stride_ks_h,
    stride_ks_o,
    stride_vs_b,
    stride_vs_h,
    stride_vs_o,
    stride_bt_b,
    stride_bt_s,
    stride_cl_b,
    stride_ob,
    stride_oh,
    stride_od,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_qh = tl.program_id(1).to(tl.int64)
    kv_head_idx = pid_qh // GQA_GROUP_SIZE

    offs_d = tl.arange(0, HEAD_DIM_PAD)
    d_mask = offs_d < HEAD_DIM

    context_len = tl.load(context_lens_ptr + pid_b * stride_cl_b)
    if context_len <= 0:
        out_ptrs = out_ptr + pid_b * stride_ob + pid_qh * stride_oh + offs_d * stride_od
        tl.store(out_ptrs, tl.zeros([HEAD_DIM_PAD], dtype=tl.float16), mask=d_mask)
        return

    q_ptrs = q_ptr + pid_b * stride_qb + pid_qh * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32) * sm_scale

    # Online softmax state kept in FP32 throughout (SM 7.5 safe, no BF16)
    m_i = tl.full([1], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM_PAD], dtype=tl.float32)

    num_blocks_seq = (context_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    for logical_blk in range(0, num_blocks_seq):
        phys_blk = tl.load(
            block_tables_ptr + pid_b * stride_bt_b + logical_blk * stride_bt_s
        ).to(tl.int64)

        for sub_off in range(0, BLOCK_SIZE, BLOCK_N):
            offs_n = sub_off + tl.arange(0, BLOCK_N)
            token_idx = logical_blk * BLOCK_SIZE + offs_n
            valid_mask = (offs_n < BLOCK_SIZE) & (token_idx < context_len)
            kv_mask = valid_mask[:, None] & d_mask[None, :]

            k_ptrs = (
                k_cache_ptr
                + phys_blk * stride_kc_b
                + kv_head_idx * stride_kc_h
                + offs_n[:, None] * stride_kc_o
                + offs_d[None, :] * stride_kc_d
            )
            ks_ptrs = (
                k_scales_ptr
                + phys_blk * stride_ks_b
                + kv_head_idx * stride_ks_h
                + offs_n * stride_ks_o
            )

            k_int8 = tl.load(k_ptrs, mask=kv_mask, other=0)
            k_scale = tl.load(ks_ptrs, mask=valid_mask, other=1.0).to(tl.float32)
            k_fp32 = k_int8.to(tl.float32) * k_scale[:, None]

            scores = tl.sum(k_fp32 * q[None, :], axis=1)
            scores = tl.where(valid_mask, scores, float("-inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(valid_mask, tl.exp(scores - m_new), 0.0)

            v_ptrs = (
                v_cache_ptr
                + phys_blk * stride_vc_b
                + kv_head_idx * stride_vc_h
                + offs_n[:, None] * stride_vc_o
                + offs_d[None, :] * stride_vc_d
            )
            vs_ptrs = (
                v_scales_ptr
                + phys_blk * stride_vs_b
                + kv_head_idx * stride_vs_h
                + offs_n * stride_vs_o
            )

            v_int8 = tl.load(v_ptrs, mask=kv_mask, other=0)
            v_scale = tl.load(vs_ptrs, mask=valid_mask, other=1.0).to(tl.float32)
            v_fp32 = v_int8.to(tl.float32) * v_scale[:, None]

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_fp32, axis=0)
            m_i = m_new

    out_val = (acc / tl.maximum(l_i, 1e-12)).to(tl.float16)
    out_ptrs = out_ptr + pid_b * stride_ob + pid_qh * stride_oh + offs_d * stride_od
    tl.store(out_ptrs, out_val, mask=d_mask)


@triton.jit
def _paged_causal_attn_int8_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scales_ptr,
    v_scales_ptr,
    block_tables_ptr,
    context_lens_ptr,
    out_ptr,
    sm_scale,
    Q_LEN,
    stride_qb,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_kc_b,
    stride_kc_h,
    stride_kc_o,
    stride_kc_d,
    stride_vc_b,
    stride_vc_h,
    stride_vc_o,
    stride_vc_d,
    stride_ks_b,
    stride_ks_h,
    stride_ks_o,
    stride_vs_b,
    stride_vs_h,
    stride_vs_o,
    stride_bt_b,
    stride_bt_s,
    stride_cl_b,
    stride_ob,
    stride_oq,
    stride_oh,
    stride_od,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_q = tl.program_id(1)
    pid_qh = tl.program_id(2).to(tl.int64)
    pid_q_64 = pid_q.to(tl.int64)
    kv_head_idx = pid_qh // GQA_GROUP_SIZE

    offs_d = tl.arange(0, HEAD_DIM_PAD)
    d_mask = offs_d < HEAD_DIM

    total_ctx = tl.load(context_lens_ptr + pid_b * stride_cl_b)
    causal_limit = total_ctx - Q_LEN + pid_q + 1
    if causal_limit > total_ctx:
        causal_limit = total_ctx

    if causal_limit <= 0:
        out_ptrs = (
            out_ptr
            + pid_b * stride_ob
            + pid_q_64 * stride_oq
            + pid_qh * stride_oh
            + offs_d * stride_od
        )
        tl.store(out_ptrs, tl.zeros([HEAD_DIM_PAD], dtype=tl.float16), mask=d_mask)
        return

    q_ptrs = (
        q_ptr
        + pid_b * stride_qb
        + pid_q_64 * stride_qq
        + pid_qh * stride_qh
        + offs_d * stride_qd
    )
    q = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32) * sm_scale

    m_i = tl.full([1], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM_PAD], dtype=tl.float32)

    num_blocks_seq = (causal_limit + BLOCK_SIZE - 1) // BLOCK_SIZE

    for logical_blk in range(0, num_blocks_seq):
        phys_blk = tl.load(
            block_tables_ptr + pid_b * stride_bt_b + logical_blk * stride_bt_s
        ).to(tl.int64)

        for sub_off in range(0, BLOCK_SIZE, BLOCK_N):
            offs_n = sub_off + tl.arange(0, BLOCK_N)
            token_idx = logical_blk * BLOCK_SIZE + offs_n
            valid_mask = (offs_n < BLOCK_SIZE) & (token_idx < causal_limit)
            kv_mask = valid_mask[:, None] & d_mask[None, :]

            k_ptrs = (
                k_cache_ptr
                + phys_blk * stride_kc_b
                + kv_head_idx * stride_kc_h
                + offs_n[:, None] * stride_kc_o
                + offs_d[None, :] * stride_kc_d
            )
            ks_ptrs = (
                k_scales_ptr
                + phys_blk * stride_ks_b
                + kv_head_idx * stride_ks_h
                + offs_n * stride_ks_o
            )

            k_int8 = tl.load(k_ptrs, mask=kv_mask, other=0)
            k_scale = tl.load(ks_ptrs, mask=valid_mask, other=1.0).to(tl.float32)
            k_fp32 = k_int8.to(tl.float32) * k_scale[:, None]

            scores = tl.sum(k_fp32 * q[None, :], axis=1)
            scores = tl.where(valid_mask, scores, float("-inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(valid_mask, tl.exp(scores - m_new), 0.0)

            v_ptrs = (
                v_cache_ptr
                + phys_blk * stride_vc_b
                + kv_head_idx * stride_vc_h
                + offs_n[:, None] * stride_vc_o
                + offs_d[None, :] * stride_vc_d
            )
            vs_ptrs = (
                v_scales_ptr
                + phys_blk * stride_vs_b
                + kv_head_idx * stride_vs_h
                + offs_n * stride_vs_o
            )

            v_int8 = tl.load(v_ptrs, mask=kv_mask, other=0)
            v_scale = tl.load(vs_ptrs, mask=valid_mask, other=1.0).to(tl.float32)
            v_fp32 = v_int8.to(tl.float32) * v_scale[:, None]

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_fp32, axis=0)
            m_i = m_new

    out_val = (acc / tl.maximum(l_i, 1e-12)).to(tl.float16)
    out_ptrs = (
        out_ptr
        + pid_b * stride_ob
        + pid_q_64 * stride_oq
        + pid_qh * stride_oh
        + offs_d * stride_od
    )
    tl.store(out_ptrs, out_val, mask=d_mask)


def paged_attention_int8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM 7.5-compatible GQA-aware INT8 PagedAttention decode kernel."""
    if q.ndim != 3:
        raise ValueError(f"Expected 3D query [batch, num_q_heads, head_dim], got {q.shape}")
    if q.dtype != torch.float16:
        raise TypeError(f"Expected float16 query, got {q.dtype}")

    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(f"Expected 4D KV cache tensors, got {k_cache.shape} and {v_cache.shape}")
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

    batch, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, cache_head_dim = k_cache.shape
    if head_dim != cache_head_dim:
        raise ValueError(f"Query head_dim {head_dim} != cache head_dim {cache_head_dim}")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

    if block_tables.ndim != 2 or block_tables.shape[0] != batch:
        raise ValueError(
            f"block_tables must have shape [{batch}, max_num_blocks], got {block_tables.shape}"
        )
    if block_tables.dtype != torch.int32:
        raise TypeError(f"block_tables must be int32, got {block_tables.dtype}")

    if context_lens.ndim != 1 or context_lens.shape[0] != batch:
        raise ValueError(f"context_lens must have shape [{batch}], got {context_lens.shape}")
    if context_lens.dtype != torch.int32:
        raise TypeError(f"context_lens must be int32, got {context_lens.dtype}")

    if out is None:
        out = torch.empty_like(q)
    else:
        if out.shape != q.shape or out.dtype != torch.float16:
            raise ValueError(f"out must match query shape {q.shape} and float16 dtype")

    if batch == 0:
        return out

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    gqa_group_size = num_q_heads // num_kv_heads
    head_dim_pad = triton.next_power_of_2(head_dim)
    block_n = min(32, triton.next_power_of_2(block_size))

    grid = (batch, num_q_heads)
    _paged_attn_int8_kernel[grid](
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        out,
        float(sm_scale),
        q.stride(0),
        q.stride(1),
        q.stride(2),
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
        block_tables.stride(0),
        block_tables.stride(1),
        context_lens.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        GQA_GROUP_SIZE=gqa_group_size,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        num_warps=4,
        num_stages=2,
    )
    return out


def paged_causal_attention_int8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM 7.5-compatible GQA-aware INT8 causal PagedAttention for prefill and multi-token verification."""
    if q.ndim != 4:
        raise ValueError(f"Expected 4D query [batch, q_len, num_q_heads, head_dim], got {q.shape}")
    if q.dtype != torch.float16:
        raise TypeError(f"Expected float16 query, got {q.dtype}")

    batch, q_len, num_q_heads, head_dim = q.shape
    if q_len == 1:
        out_3d = None if out is None else out.squeeze(1)
        res = paged_attention_int8(
            q.squeeze(1),
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            block_tables,
            context_lens,
            sm_scale=sm_scale,
            out=out_3d,
        )
        return res.unsqueeze(1) if out is None else out

    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(f"Expected matching 4D KV cache tensors, got {k_cache.shape} and {v_cache.shape}")
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError(f"Expected int8 KV caches, got {k_cache.dtype} and {v_cache.dtype}")
    if k_scales.shape != k_cache.shape[:3] or v_scales.shape != v_cache.shape[:3]:
        raise ValueError("Scale shapes must match KV cache prefix")
    if k_scales.dtype != torch.float16 or v_scales.dtype != torch.float16:
        raise TypeError("Expected float16 scales")

    _, num_kv_heads, block_size, cache_head_dim = k_cache.shape
    if head_dim != cache_head_dim:
        raise ValueError(f"Query head_dim {head_dim} != cache head_dim {cache_head_dim}")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.dtype != torch.int32:
        raise ValueError("block_tables must be int32 [batch, max_num_blocks]")
    if context_lens.ndim != 1 or context_lens.shape[0] != batch or context_lens.dtype != torch.int32:
        raise ValueError("context_lens must be int32 [batch]")

    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape or out.dtype != torch.float16:
        raise ValueError(f"out must match query shape {q.shape} and float16 dtype")

    if batch == 0 or q_len == 0:
        return out

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    gqa_group_size = num_q_heads // num_kv_heads
    head_dim_pad = triton.next_power_of_2(head_dim)
    block_n = min(32, triton.next_power_of_2(block_size))

    grid = (batch, q_len, num_q_heads)
    _paged_causal_attn_int8_kernel[grid](
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        out,
        float(sm_scale),
        q_len,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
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
        block_tables.stride(0),
        block_tables.stride(1),
        context_lens.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        GQA_GROUP_SIZE=gqa_group_size,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=head_dim_pad,
        num_warps=4,
        num_stages=2,
    )
    return out

