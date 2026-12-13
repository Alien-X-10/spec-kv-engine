from __future__ import annotations

import math

import pytest
import torch


def _reference_paged_attention_fp32(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    batch, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, _ = k_cache.shape
    gqa_group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q)

    for b in range(batch):
        ctx_len = int(context_lens[b].item())
        if ctx_len <= 0:
            continue

        k_list = []
        v_list = []
        for pos in range(ctx_len):
            blk = int(block_tables[b, pos // block_size].item())
            off = pos % block_size
            k_tok = k_cache[blk, :, off, :].float() * k_scales[blk, :, off].float().unsqueeze(-1)
            v_tok = v_cache[blk, :, off, :].float() * v_scales[blk, :, off].float().unsqueeze(-1)
            k_list.append(k_tok)
            v_list.append(v_tok)

        # [ctx_len, num_kv_heads, head_dim] -> [ctx_len, num_q_heads, head_dim]
        k_seq = torch.stack(k_list, dim=0).repeat_interleave(gqa_group, dim=1)
        v_seq = torch.stack(v_list, dim=0).repeat_interleave(gqa_group, dim=1)

        q_b = q[b].float()  # [num_q_heads, head_dim]
        scores = torch.einsum("hd,thd->ht", q_b, k_seq) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("ht,thd->hd", probs, v_seq).to(torch.float16)

    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_q_heads,num_kv_heads,block_size,head_dim,context_lens", [
    (8, 8, 16, 128, [1, 15, 16, 17]),       # MHA + exact block boundaries
    (32, 8, 16, 128, [0, 7, 64, 133]),      # Llama-3 style 4:1 GQA + zero-len + ragged
    (16, 2, 8, 64, [3, 9, 41]),             # 8:1 GQA + small block_size
    (12, 4, 32, 96, [5, 32, 65]),           # 3:1 GQA + non-pow2 head_dim + block_size=32
])
def test_paged_attention_int8_vs_fp32_reference(
    num_q_heads: int,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
    context_lens: list[int],
) -> None:
    from spec_kv.kernels.kv_write_int8 import kv_write_int8
    from spec_kv.kernels.paged_attn_int8 import paged_attention_int8
    from spec_kv.kv_cache import pack_block_tables

    torch.manual_seed(123)
    device = torch.device("cuda")
    batch = len(context_lens)

    max_blocks_per_seq = max(((cl + block_size - 1) // block_size for cl in context_lens), default=1)
    total_needed_blocks = sum((cl + block_size - 1) // block_size for cl in context_lens)
    num_blocks = max(total_needed_blocks + 8, 16)

    k_cache = torch.zeros((num_blocks, num_kv_heads, block_size, head_dim), device=device, dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.ones((num_blocks, num_kv_heads, block_size), device=device, dtype=torch.float16)
    v_scales = torch.ones_like(k_scales)

    # Shuffle physical blocks across the pool so access is genuinely non-contiguous
    free_pool = torch.randperm(num_blocks, device="cpu").tolist()
    py_block_tables: list[list[int]] = []
    all_slots: list[int] = []
    for cl in context_lens:
        nb = (cl + block_size - 1) // block_size
        bt = [free_pool.pop() for _ in range(nb)]
        py_block_tables.append(bt)
        for pos in range(cl):
            all_slots.append(bt[pos // block_size] * block_size + (pos % block_size))

    total_tokens = sum(context_lens)
    if total_tokens > 0:
        k_tokens = (torch.randn((total_tokens, num_kv_heads, head_dim), device=device) * 1.5).to(torch.float16)
        v_tokens = (torch.randn((total_tokens, num_kv_heads, head_dim), device=device) * 1.5).to(torch.float16)
        slot_mapping = torch.tensor(all_slots, device=device, dtype=torch.int32)
        kv_write_int8(k_tokens, v_tokens, k_cache, v_cache, k_scales, v_scales, slot_mapping)

    q = (torch.randn((batch, num_q_heads, head_dim), device=device) * 1.2).to(torch.float16)
    block_tables = pack_block_tables(py_block_tables, device=device)
    ctx_lens_t = torch.tensor(context_lens, device=device, dtype=torch.int32)
    sm_scale = 1.0 / math.sqrt(head_dim)

    out_triton = paged_attention_int8(
        q, k_cache, v_cache, k_scales, v_scales, block_tables, ctx_lens_t, sm_scale=sm_scale
    )
    out_ref = _reference_paged_attention_fp32(
        q, k_cache, v_cache, k_scales, v_scales, block_tables, ctx_lens_t, sm_scale=sm_scale
    )

    assert out_triton.dtype == torch.float16
    assert out_triton.shape == (batch, num_q_heads, head_dim)
    assert torch.isfinite(out_triton).all()
    assert torch.allclose(out_triton, out_ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_end_to_end_speculative_kv_pipeline() -> None:
    from spec_kv.kernels.kv_write_int8 import kv_write_int8
    from spec_kv.kernels.paged_attn_int8 import paged_attention_int8
    from spec_kv.kv_cache import PagedKVCache

    torch.manual_seed(7)
    device = torch.device("cuda")
    cache = PagedKVCache(
        num_layers=2,
        num_blocks=32,
        num_kv_heads=4,
        block_size=16,
        head_dim=64,
        device=device,
    )
    bm = cache.block_manager

    # Sequence 101: prompt length 20, Sequence 102: prompt length 11
    assert bm.reserve_speculative(101, 20)
    slots_101 = cache.compute_slot_mapping(101, 0, 20, device=device)
    k_101 = torch.randn((20, 4, 64), device=device, dtype=torch.float16)
    v_101 = torch.randn((20, 4, 64), device=device, dtype=torch.float16)
    kv_write_int8(k_101, v_101, *cache.layer_tensors(0), slots_101)
    bm.commit_and_rollback(101, 20)

    assert bm.reserve_speculative(102, 11)
    slots_102 = cache.compute_slot_mapping(102, 0, 11, device=device)
    k_102 = torch.randn((11, 4, 64), device=device, dtype=torch.float16)
    v_102 = torch.randn((11, 4, 64), device=device, dtype=torch.float16)
    kv_write_int8(k_102, v_102, *cache.layer_tensors(0), slots_102)
    bm.commit_and_rollback(102, 11)

    # Speculate 6 draft tokens on seq 101, write them, accept only 2 (rolls back 4)
    assert bm.reserve_speculative(101, 6)
    draft_slots = cache.compute_slot_mapping(101, 20, 6, device=device)
    k_draft = torch.randn((6, 4, 64), device=device, dtype=torch.float16)
    v_draft = torch.randn((6, 4, 64), device=device, dtype=torch.float16)
    kv_write_int8(k_draft, v_draft, *cache.layer_tensors(0), draft_slots)
    bm.commit_and_rollback(101, 2)
    assert bm.verify_invariants()
    assert bm.get_committed_len(101) == 22

    # Run decode attention across both sequences at layer 0
    seq_ids = [101, 102]
    block_tables = cache.build_block_table_tensor(seq_ids, device=device)
    context_lens = cache.build_context_lens_tensor(seq_ids, device=device)
    q = torch.randn((2, 16, 64), device=device, dtype=torch.float16)

    kc, vc, ks, vs = cache.layer_tensors(0)
    out = paged_attention_int8(q, kc, vc, ks, vs, block_tables, context_lens)
    ref = _reference_paged_attention_fp32(
        q, kc, vc, ks, vs, block_tables, context_lens, sm_scale=1.0 / math.sqrt(64)
    )
    assert torch.allclose(out, ref, atol=2e-3, rtol=2e-3)
