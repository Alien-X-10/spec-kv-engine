from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch

from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.models.cuda_graph_runner import CUDAGraphDraftRunner
from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter
from spec_kv.speculative.engine import SpeculativeEngine


CODE_PROMPT = (
    "Write a complete, well-documented Python implementation of a thread-safe LRU cache "
    "using collections.OrderedDict and threading.RLock, including get, put, capacity eviction, "
    "and unit tests."
)

HIGH_ENTROPY_PROMPT = (
    "Invent 15 completely unrelated surreal phrases combining bizarre culinary metaphors, "
    "obscure astrophysics jargon, and arbitrary 3-digit numbers without repeating any structure or theme."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5 Colab T4 Benchmarks: CUDA Graph Draft Capture & Speculative Speedup"
    )
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load target model in 4-bit NF4 via BitsAndBytesConfig (default: True for non-GPTQ/AWQ models)",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--lookahead-k", type=int, default=5)
    parser.add_argument("--bench-5a-repeats", type=int, default=50)
    return parser.parse_args()


def _encode_chat(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer.encode(formatted, return_tensors="pt", add_special_tokens=False).to(device)
    return tokenizer.encode(text, return_tensors="pt").to(device)


@torch.inference_mode()
def _bench_draft_latency(
    runner,
    kv_cache: Int8KVCachePool,
    batch_size: int,
    ctx_len: int,
    device: torch.device,
    repeats: int,
) -> float:
    bm = kv_cache.block_manager
    block_size = kv_cache.block_size
    seq_ids = [5000 + b for b in range(batch_size)]
    for sid in seq_ids:
        assert bm.reserve_speculative(sid, ctx_len + 1)
        bm.commit_and_rollback(sid, ctx_len + 1)

    in_ids = torch.randint(1, min(1000, runner.vocab_size), (batch_size, 1), dtype=torch.int64, device=device)
    pos_ids = torch.full((batch_size, 1), ctx_len, dtype=torch.int64, device=device)
    slot_list = [
        bm.get_block_table(sid)[ctx_len // block_size] * block_size + (ctx_len % block_size)
        for sid in seq_ids
    ]
    slots_t = torch.tensor(slot_list, dtype=torch.int32, device=device)
    bt_t = kv_cache.build_block_table_tensor(seq_ids, device=device)
    ctx_t = torch.full((batch_size,), ctx_len + 1, dtype=torch.int32, device=device)

    for _ in range(5):
        _ = runner.forward_step(in_ids, pos_ids, kv_cache, slots_t, bt_t, ctx_t)
    torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = runner.forward_step(in_ids, pos_ids, kv_cache, slots_t, bt_t, ctx_t)
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    for sid in seq_ids:
        bm.free_sequence(sid)
    assert bm.verify_invariants()
    return statistics.median(times_ms)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA GPU not available; skipping Phase 5 T4 CUDA Graph benchmark.", file=sys.stderr)
        sys.exit(1)

    from transformers import AutoTokenizer

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    use_4bit = (
        args.load_in_4bit
        if args.load_in_4bit is not None
        else ("gptq" not in args.target_model.lower() and "awq" not in args.target_model.lower())
    )
    print(f"GPU: {gpu_name} (SM {cap[0]}.{cap[1]})")
    print(f"Target: {args.target_model} (4-bit NF4={use_4bit})")
    print(f"Draft : {args.draft_model} (FP16)")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    eos_id = tokenizer.eos_token_id

    draft_adapter = HFPagedModelAdapter.from_pretrained(
        args.draft_model, device=device, dtype=torch.float16, load_in_4bit=False
    )

    # =====================================================================
    # Bench 5A: Draft Kernel Launch Latency (Eager vs. CUDA Graph)
    # =====================================================================
    bench_batches = (1, 2, 4, 8, 16)
    pool_blocks = max(args.num_blocks, 384)
    draft_pool = Int8KVCachePool(
        num_layers=draft_adapter.num_layers,
        num_blocks=pool_blocks,
        num_kv_heads=draft_adapter.num_kv_heads,
        block_size=args.block_size,
        head_dim=draft_adapter.head_dim,
        device=device,
    )

    torch.cuda.reset_peak_memory_stats(device)
    graph_runner = CUDAGraphDraftRunner(
        model=draft_adapter,
        kv_cache=draft_pool,
        batch_sizes=bench_batches,
        max_num_blocks=256,
        warmup_steps=3,
    )
    graph_runner.capture()
    assert draft_pool.block_manager.verify_invariants()
    graph_capture_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    print(
        f"\n=== Bench 5A: Draft T_dft(1) Launch Latency (ctx=256, {args.bench_5a_repeats} repeats) ==="
    )
    print(
        f"{'Batch':>5} | {'Eager T_dft(1) (ms)':>19} | {'CUDA Graph T_dft(1) (ms)':>24} | {'Speedup':>8}"
    )
    print("-" * 66)

    for bsz in bench_batches:
        eager_ms = _bench_draft_latency(
            draft_adapter, draft_pool, bsz, ctx_len=256, device=device, repeats=args.bench_5a_repeats
        )
        cg_ms = _bench_draft_latency(
            graph_runner, draft_pool, bsz, ctx_len=256, device=device, repeats=args.bench_5a_repeats
        )
        spd = eager_ms / max(cg_ms, 1e-9)
        print(f"{bsz:>5} | {eager_ms:>19.3f} | {cg_ms:>24.3f} | {spd:>7.2f}x")
    print(f"Bench 5A Peak VRAM (Draft + CUDA Graph Pool): {graph_capture_vram_mb:.2f} MB")

    # Release Bench 5A graph pool before loading 7B target for Bench 5B
    del graph_runner, draft_pool
    torch.cuda.empty_cache()

    # =====================================================================
    # Bench 5B: End-to-End Speculative Speedup (K=0 vs Eager K=5 vs CUDA Graph K=5)
    # =====================================================================
    target_adapter = HFPagedModelAdapter.from_pretrained(
        args.target_model, device=device, dtype=torch.float16, load_in_4bit=use_4bit
    )

    engine_eager = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=256,
        draft_num_blocks=256,
        block_size=args.block_size,
        use_cuda_graph_draft=False,
    )
    engine_cg = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_kv_cache=engine_eager.target_kv_cache,
        draft_num_blocks=256,
        block_size=args.block_size,
        use_cuda_graph_draft=True,
        cuda_graph_batch_sizes=(1,),
    )

    warm_prompt = _encode_chat(tokenizer, "Hello", device)
    _ = engine_eager.generate(warm_prompt, max_new_tokens=16, lookahead_k=args.lookahead_k, temperature=0.0, eos_token_id=eos_id)
    _ = engine_cg.generate(warm_prompt, max_new_tokens=16, lookahead_k=args.lookahead_k, temperature=0.0, eos_token_id=eos_id)
    _ = engine_eager.generate(warm_prompt, max_new_tokens=16, lookahead_k=0, temperature=0.0, eos_token_id=eos_id)

    regimes = [
        ("Code (High-Accept)", CODE_PROMPT, 0.0),
        ("High-Entropy (Low-Accept)", HIGH_ENTROPY_PROMPT, 1.0),
    ]

    print(f"\n=== Bench 5B: End-to-End Speculative Speedup (K={args.lookahead_k}, max_new_tokens={args.max_new_tokens}) ===")
    print(
        f"{'Regime':<26} | {'Mode':<16} | {'Tok/s':>7} | {'TPOT (ms)':>9} | "
        f"{'alpha':>6} | {'T_dft(1) ms':>11} | {'Speedup':>7} | {'VRAM (MB)':>10}"
    )
    print("-" * 112)

    for label, prompt_txt, temp in regimes:
        prompt_ids = _encode_chat(tokenizer, prompt_txt, device)

        # K=0 Baseline
        torch.cuda.reset_peak_memory_stats(device)
        res_base = engine_eager.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            lookahead_k=0,
            temperature=temp,
            eos_token_id=eos_id,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        vram_base = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        base_tps = max(res_base.tokens_per_sec, 1e-9)
        print(
            f"{label:<26} | {'Baseline (K=0)':<16} | {res_base.tokens_per_sec:>7.2f} | "
            f"{res_base.tpot_ms:>9.2f} | {'n/a':>6} | {'n/a':>11} | {'1.00x':>7} | {vram_base:>10.2f}"
        )

        # K=5 Eager Draft
        torch.cuda.reset_peak_memory_stats(device)
        res_eager = engine_eager.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            lookahead_k=args.lookahead_k,
            temperature=temp,
            eos_token_id=eos_id,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        vram_eager = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        print(
            f"{label:<26} | {'Eager (K=5)':<16} | {res_eager.tokens_per_sec:>7.2f} | "
            f"{res_eager.tpot_ms:>9.2f} | {res_eager.acceptance_rate:>6.3f} | "
            f"{res_eager.avg_draft_step_ms:>11.2f} | {res_eager.tokens_per_sec / base_tps:>6.2f}x | {vram_eager:>10.2f}"
        )

        # K=5 CUDA Graph Draft
        torch.cuda.reset_peak_memory_stats(device)
        res_cg = engine_cg.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            lookahead_k=args.lookahead_k,
            temperature=temp,
            eos_token_id=eos_id,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        vram_cg = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        print(
            f"{label:<26} | {'CUDAGraph (K=5)':<16} | {res_cg.tokens_per_sec:>7.2f} | "
            f"{res_cg.tpot_ms:>9.2f} | {res_cg.acceptance_rate:>6.3f} | "
            f"{res_cg.avg_draft_step_ms:>11.2f} | {res_cg.tokens_per_sec / base_tps:>6.2f}x | {vram_cg:>10.2f}"
        )


if __name__ == "__main__":
    main()
