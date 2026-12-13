from __future__ import annotations

import math
import sys

import torch
import triton

from spec_kv.kernels.kv_write_int8 import kv_write_int8
from spec_kv.kernels.paged_attn_int8 import paged_attention_int8
from spec_kv.kv_cache import PagedKVCache


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def estimate_decode_bytes(
    batch: int,
    ctx_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
) -> int:
    q_bytes = batch * num_q_heads * head_dim * 2
    out_bytes = batch * num_q_heads * head_dim * 2
    kv_int8_bytes = 2 * batch * ctx_len * num_kv_heads * head_dim * 1
    kv_scale_bytes = 2 * batch * ctx_len * num_kv_heads * 2
    bt_bytes = batch * ceil_div(ctx_len, block_size) * 4
    return q_bytes + out_bytes + kv_int8_bytes + kv_scale_bytes + bt_bytes


def run_benchmarks() -> None:
    if not torch.cuda.is_available():
        print("CUDA GPU not available; skipping T4 Phase 1 benchmark.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    print(f"GPU: {gpu_name} (SM {cap[0]}.{cap[1]})")

    # Typical 7B-8B GQA model single-layer shape (e.g., Llama-3-8B / Mistral-7B style)
    num_layers = 1
    num_q_heads = 32
    num_kv_heads = 8
    head_dim = 128
    block_size = 16
    batch_sizes = [1, 4, 16, 32]
    context_lens = [128, 512, 2048]

    max_batch = max(batch_sizes)
    max_ctx = max(context_lens)
    total_blocks = max_batch * ceil_div(max_ctx, block_size) + 64

    torch.cuda.reset_peak_memory_stats(device)
    cache = PagedKVCache(
        num_layers=num_layers,
        num_blocks=total_blocks,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_dim=head_dim,
        device=device,
    )
    kc, vc, ks, vs = cache.layer_tensors(0)
    print(
        f"Pre-allocated 1-layer INT8 KV pool: {total_blocks} blocks "
        f"({cache.memory_footprint_mb():.2f} MB)"
    )

    # Benchmark kv_write_int8 on a decode/draft batch of tokens
    print("\n=== kv_write_int8 Latency ===")
    print(f"{'Tokens':>8} | {'Median (ms)':>12} | {'Effective BW (GB/s)':>20}")
    print("-" * 48)
    for num_tokens in [1, 8, 32, 128, 512]:
        k_in = torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=torch.float16)
        v_in = torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=torch.float16)
        slots = torch.arange(num_tokens, device=device, dtype=torch.int32)

        bench_res = triton.testing.do_bench(
            lambda: kv_write_int8(k_in, v_in, kc, vc, ks, vs, slots),
            quantiles=[0.5],
        )
        median_ms = bench_res[0] if isinstance(bench_res, (list, tuple)) else float(bench_res)
        # Read FP16 K+V (2*2B) + Write INT8 K+V (2*1B) + Write FP16 scales (2*2B)
        rw_bytes = num_tokens * num_kv_heads * (2 * head_dim * 2 + 2 * head_dim * 1 + 2 * 2)
        bw_gbs = rw_bytes / (median_ms * 1e-3) / 1e9
        print(f"{num_tokens:>8} | {median_ms:>12.4f} | {bw_gbs:>20.2f}")

    # Benchmark paged_attention_int8 across batch sizes & context lengths
    print("\n=== paged_attention_int8 Decode Sweep (GQA 32Q / 8KV, D=128, blk=16) ===")
    print(
        f"{'Batch':>6} | {'CtxLen':>7} | {'Median (ms)':>12} | {'p20 (ms)':>10} | "
        f"{'p80 (ms)':>10} | {'Eff BW (GB/s)':>14}"
    )
    print("-" * 74)

    sm_scale = 1.0 / math.sqrt(head_dim)
    for batch in batch_sizes:
        for ctx_len in context_lens:
            blocks_per_seq = ceil_div(ctx_len, block_size)
            bt_list = [
                list(range(b * blocks_per_seq, (b + 1) * blocks_per_seq))
                for b in range(batch)
            ]
            block_tables = torch.tensor(bt_list, dtype=torch.int32, device=device)
            ctx_tensor = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)
            q = torch.randn((batch, num_q_heads, head_dim), device=device, dtype=torch.float16)
            out = torch.empty_like(q)

            # Populate the addressed blocks with quantized values once before timing
            total_slots = batch * blocks_per_seq * block_size
            k_fill = torch.randn((total_slots, num_kv_heads, head_dim), device=device, dtype=torch.float16)
            v_fill = torch.randn((total_slots, num_kv_heads, head_dim), device=device, dtype=torch.float16)
            fill_slots = torch.arange(total_slots, device=device, dtype=torch.int32)
            kv_write_int8(k_fill, v_fill, kc, vc, ks, vs, fill_slots)

            median_ms, p20_ms, p80_ms = triton.testing.do_bench(
                lambda: paged_attention_int8(
                    q, kc, vc, ks, vs, block_tables, ctx_tensor, sm_scale=sm_scale, out=out
                ),
                quantiles=[0.5, 0.2, 0.8],
            )
            rw_bytes = estimate_decode_bytes(
                batch, ctx_len, num_q_heads, num_kv_heads, head_dim, block_size
            )
            eff_bw = rw_bytes / (median_ms * 1e-3) / 1e9
            print(
                f"{batch:>6} | {ctx_len:>7} | {median_ms:>12.4f} | {p20_ms:>10.4f} | "
                f"{p80_ms:>10.4f} | {eff_bw:>14.2f}"
            )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    print(f"\nPeak CUDA allocated VRAM during benchmark: {peak_mb:.2f} MB")


if __name__ == "__main__":
    run_benchmarks()
