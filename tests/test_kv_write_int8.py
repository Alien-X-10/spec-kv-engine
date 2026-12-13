from __future__ import annotations

import pytest
import torch


def _reference_quantize_int8(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    x_fp32 = x.float()
    absmax = x_fp32.abs().amax(dim=-1)
    scale_fp16 = torch.clamp(absmax / 127.0, min=eps).to(torch.float16)
    safe_scale = torch.clamp(scale_fp16.float(), min=eps).unsqueeze(-1)
    scaled = torch.clamp(x_fp32 / safe_scale, min=-127.0, max=127.0)
    rounded = torch.where(scaled >= 0.0, scaled + 0.5, scaled - 0.5).to(torch.int32)
    q_int8 = torch.clamp(rounded, -127, 127).to(torch.int8)
    return q_int8, scale_fp16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens,num_kv_heads,block_size,head_dim", [
    (1, 8, 16, 128),
    (17, 4, 8, 64),
    (35, 8, 16, 96),
    (64, 2, 32, 128),
])
def test_kv_write_int8_scatter_and_quantization(
    num_tokens: int,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
) -> None:
    from spec_kv.kernels.kv_write_int8 import kv_write_int8

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_blocks = 32

    k = (torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=torch.float32) * 3.5).to(torch.float16)
    v = (torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=torch.float32) * 2.0).to(torch.float16)

    # Inject an all-zero vector and a large-magnitude vector on token 0 if present
    k[0, 0].zero_()
    v[0, -1] = torch.linspace(-40.0, 40.0, head_dim, device=device, dtype=torch.float16)

    # Random unique slot permutation across the pool
    total_slots = num_blocks * block_size
    perm = torch.randperm(total_slots, device=device, dtype=torch.int32)[:num_tokens]

    k_cache = torch.zeros((num_blocks, num_kv_heads, block_size, head_dim), device=device, dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros((num_blocks, num_kv_heads, block_size), device=device, dtype=torch.float16)
    v_scales = torch.zeros_like(k_scales)

    kv_write_int8(k, v, k_cache, v_cache, k_scales, v_scales, perm)

    ref_kq, ref_ks = _reference_quantize_int8(k)
    ref_vq, ref_vs = _reference_quantize_int8(v)

    for tok_idx in range(num_tokens):
        slot = int(perm[tok_idx].item())
        blk = slot // block_size
        off = slot % block_size

        got_kq = k_cache[blk, :, off, :]
        got_vq = v_cache[blk, :, off, :]
        got_ks = k_scales[blk, :, off]
        got_vs = v_scales[blk, :, off]

        assert torch.allclose(got_ks.float(), ref_ks[tok_idx].float(), rtol=1e-3, atol=1e-6)
        assert torch.allclose(got_vs.float(), ref_vs[tok_idx].float(), rtol=1e-3, atol=1e-6)
        assert (got_kq.int() - ref_kq[tok_idx].int()).abs().max().item() <= 1
        assert (got_vq.int() - ref_vq[tok_idx].int()).abs().max().item() <= 1
        assert got_kq.min().item() >= -127 and got_kq.max().item() <= 127
        assert got_vq.min().item() >= -127 and got_vq.max().item() <= 127

        # Verify dequantization accuracy
        deq_k = got_kq.float() * got_ks.float().unsqueeze(-1)
        deq_v = got_vq.float() * got_vs.float().unsqueeze(-1)
        assert (deq_k - k[tok_idx].float()).abs().max().item() <= got_ks.float().max().item() * 0.55 + 1e-3
        assert (deq_v - v[tok_idx].float()).abs().max().item() <= got_vs.float().max().item() * 0.55 + 1e-3

    # Token 0 head 0 was all zeros -> scale clamped to eps=1e-6 (in fp16) and quantized values 0
    slot0 = int(perm[0].item())
    blk0, off0 = slot0 // block_size, slot0 % block_size
    assert torch.all(k_cache[blk0, 0, off0] == 0)
    assert k_scales[blk0, 0, off0].item() == pytest.approx(float(torch.tensor(1e-6, dtype=torch.float16).item()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_write_int8_negative_slots_ignored() -> None:
    from spec_kv.kernels.kv_write_int8 import kv_write_int8

    device = torch.device("cuda")
    k = torch.ones((2, 2, 64), device=device, dtype=torch.float16)
    v = torch.ones((2, 2, 64), device=device, dtype=torch.float16)
    k_cache = torch.full((4, 2, 8, 64), 7, device=device, dtype=torch.int8)
    v_cache = torch.full((4, 2, 8, 64), 9, device=device, dtype=torch.int8)
    k_scales = torch.ones((4, 2, 8), device=device, dtype=torch.float16)
    v_scales = torch.ones((4, 2, 8), device=device, dtype=torch.float16)
    slot_mapping = torch.tensor([-1, 10], device=device, dtype=torch.int32)

    kv_write_int8(k, v, k_cache, v_cache, k_scales, v_scales, slot_mapping)

    # Slot 10 = block 1, offset 2 should be written; rest untouched
    assert torch.all(k_cache[0] == 7)
    assert torch.all(v_cache[0] == 9)
    assert torch.all(k_cache[1, :, 2, :] == 127)
    assert torch.all(v_cache[1, :, 2, :] == 127)
