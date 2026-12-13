from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch

from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter
from spec_kv.scheduler import ContinuousBatchScheduler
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

HETEROGENEOUS_PROMPTS = [
    ("Give a one-sentence definition of virtual memory.", 24),
    ("Write a Python function to check if a string is a palindrome.", 64),
    ("List 3 prime numbers greater than 100.", 24),
    ("Explain paged attention in 2 short paragraphs.", 128),
    ("Write a concise SQL query to find duplicate emails in a users table.", 48),
    ("Implement binary search in Python with edge case comments.", 96),
    ("Summarize why INT8 KV caching saves VRAM on a 16 GB GPU.", 160),
    ("Name the planets in our solar system in order.", 32),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 Colab T4 Benchmarks: Continuous Batching & Speculative Failure-Mode Crossover"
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
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--lookahead-k", type=int, default=5)
    parser.add_argument("--spec-tokens", type=int, default=128)
    return parser.parse_args()


def _encode_chat(tokenizer, text: str) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer.encode(formatted, add_special_tokens=False)
    return tokenizer.encode(text)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (pct / 100.0) * float(len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


@torch.inference_mode()
def _run_static_batching(
    adapter: HFPagedModelAdapter,
    requests: list[tuple[list[int], int]],
    num_blocks: int,
    block_size: int,
    static_batch_size: int,
    eos_token_id: int | None,
    device: torch.device,
) -> dict[str, float | int]:
    """Run static batching on the same paged INT8 pool: sequences wait until the longest in their batch ends."""
    kv_cache = Int8KVCachePool(
        num_layers=adapter.num_layers,
        num_blocks=num_blocks,
        num_kv_heads=adapter.num_kv_heads,
        block_size=block_size,
        head_dim=adapter.head_dim,
        device=device,
    )
    bm = kv_cache.block_manager

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    wall_start = time.perf_counter()

    ttfts: list[float] = []
    tpots: list[float] = []
    total_generated = 0
    total_decode_slots = 0
    wasted_decode_slots = 0

    for chunk_start in range(0, len(requests), static_batch_size):
        chunk = requests[chunk_start : chunk_start + static_batch_size]
        bsz = len(chunk)
        seq_ids = [chunk_start + i + 1 for i in range(bsz)]
        max_steps = max(max_new for _, max_new in chunk)

        # Prefill each sequence in the static batch
        next_tokens: list[int] = []
        finished = [False] * bsz
        gen_counts = [0] * bsz
        first_tok_times: list[float] = []
        finish_times: list[float | None] = [None] * bsz

        for i, (prompt, max_new) in enumerate(chunk):
            sid = seq_ids[i]
            p_len = len(prompt)
            assert bm.reserve_speculative(sid, p_len)
            in_t = torch.tensor([prompt], dtype=torch.int64, device=device)
            pos_t = torch.arange(0, p_len, dtype=torch.int64, device=device).unsqueeze(0)
            slots = kv_cache.compute_slot_mapping(sid, 0, p_len, device=device)
            bt = kv_cache.build_block_table_tensor([sid], device=device)
            ctx = torch.tensor([p_len], dtype=torch.int32, device=device)
            logits = adapter.forward_step(in_t, pos_t, kv_cache, slots, bt, ctx)
            bm.commit_and_rollback(sid, p_len)

            tok = int(logits[:, -1, :].argmax(dim=-1).item())
            now = time.perf_counter()
            first_tok_times.append(now)
            ttfts.append((now - wall_start) * 1000.0)
            gen_counts[i] = 1
            total_generated += 1
            next_tokens.append(tok)
            if (eos_token_id is not None and tok == eos_token_id) or max_new <= 1:
                finished[i] = True
                finish_times[i] = now

        # Static batched decode until EVERY request in the chunk finishes (holding all KV blocks)
        for _step in range(1, max_steps):
            if all(finished):
                break
            in_rows: list[list[int]] = []
            pos_rows: list[list[int]] = []
            slot_rows: list[int] = []
            for i in range(bsz):
                sid = seq_ids[i]
                assert bm.reserve_speculative(sid, 1)
                cur_pos = bm.get_committed_len(sid)
                bt = bm.get_block_table(sid)
                slot = bt[cur_pos // block_size] * block_size + (cur_pos % block_size)
                in_rows.append([next_tokens[i]])
                pos_rows.append([cur_pos])
                slot_rows.append(slot)

            logits = adapter.forward_step(
                torch.tensor(in_rows, dtype=torch.int64, device=device),
                torch.tensor(pos_rows, dtype=torch.int64, device=device),
                kv_cache,
                torch.tensor(slot_rows, dtype=torch.int32, device=device),
                kv_cache.build_block_table_tensor(seq_ids, device=device),
                kv_cache.build_context_lens_tensor(seq_ids, device=device, use_speculative=True),
            )
            for sid in seq_ids:
                bm.commit_and_rollback(sid, 1)

            total_decode_slots += bsz
            now = time.perf_counter()
            preds = logits[:, -1, :].argmax(dim=-1).tolist()
            for i, tok in enumerate(preds):
                if finished[i]:
                    wasted_decode_slots += 1
                    continue
                gen_counts[i] += 1
                total_generated += 1
                next_tokens[i] = int(tok)
                _, max_new = chunk[i]
                if (eos_token_id is not None and int(tok) == eos_token_id) or gen_counts[i] >= max_new:
                    finished[i] = True
                    finish_times[i] = now

        for i in range(bsz):
            bm.free_sequence(seq_ids[i])
            f_time = finish_times[i] or time.perf_counter()
            if gen_counts[i] > 1:
                tpots.append(((f_time - first_tok_times[i]) * 1000.0) / float(gen_counts[i] - 1))

        assert bm.verify_invariants()
        assert bm.num_free_blocks() == num_blocks

    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - wall_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return {
        "throughput_tok_s": float(total_generated) / elapsed_s,
        "p50_ttft_ms": _percentile(ttfts, 50.0),
        "p95_ttft_ms": _percentile(ttfts, 95.0),
        "p50_tpot_ms": _percentile(tpots, 50.0),
        "p95_tpot_ms": _percentile(tpots, 95.0),
        "peak_vram_mb": peak_vram_mb,
        "total_decode_slots": total_decode_slots,
        "wasted_decode_slots": wasted_decode_slots,
    }


@torch.inference_mode()
def _time_forward_step(
    adapter: HFPagedModelAdapter,
    kv_cache: Int8KVCachePool,
    batch_size: int,
    q_len: int,
    ctx_len: int,
    device: torch.device,
    repeats: int = 12,
) -> float:
    """Measure median latency (ms) of a single forward_step with batch_size and q_len at ctx_len."""
    bm = kv_cache.block_manager
    block_size = kv_cache.block_size
    blocks_per_seq = (ctx_len + q_len + block_size - 1) // block_size

    seq_ids = [1000 + b for b in range(batch_size)]
    for sid in seq_ids:
        assert bm.reserve_speculative(sid, ctx_len + q_len)
        bm.commit_and_rollback(sid, ctx_len + q_len)

    in_ids = torch.randint(1, min(1000, adapter.vocab_size), (batch_size, q_len), dtype=torch.int64, device=device)
    pos_ids = torch.arange(ctx_len, ctx_len + q_len, dtype=torch.int64, device=device).unsqueeze(0).expand(batch_size, q_len)
    slot_list = []
    for sid in seq_ids:
        bt = bm.get_block_table(sid)
        for pos in range(ctx_len, ctx_len + q_len):
            slot_list.append(bt[pos // block_size] * block_size + (pos % block_size))
    slots_t = torch.tensor(slot_list, dtype=torch.int32, device=device)
    bt_t = kv_cache.build_block_table_tensor(seq_ids, device=device)
    ctx_t = torch.full((batch_size,), ctx_len + q_len, dtype=torch.int32, device=device)

    # Warmup
    for _ in range(3):
        _ = adapter.forward_step(in_ids, pos_ids, kv_cache, slots_t, bt_t, ctx_t)
    torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = adapter.forward_step(in_ids, pos_ids, kv_cache, slots_t, bt_t, ctx_t)
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    for sid in seq_ids:
        bm.free_sequence(sid)
    assert bm.verify_invariants()
    assert blocks_per_seq > 0
    return statistics.median(times_ms)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA GPU not available; skipping Phase 3 T4 benchmark.", file=sys.stderr)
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
    print(f"Draft : {args.draft_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    eos_id = tokenizer.eos_token_id

    target_adapter = HFPagedModelAdapter.from_pretrained(
        args.target_model, device=device, dtype=torch.float16, load_in_4bit=use_4bit
    )

    # Build 16 heterogeneous requests
    requests: list[tuple[list[int], int]] = []
    for i in range(args.num_requests):
        text, max_new = HETEROGENEOUS_PROMPTS[i % len(HETEROGENEOUS_PROMPTS)]
        requests.append((_encode_chat(tokenizer, text), max_new))

    # =====================================================================
    # Benchmark 1: Continuous Batching vs. Static Batching (16 requests)
    # =====================================================================
    print("\n=== Benchmark 1: Continuous vs. Static Batching (16 Heterogeneous Requests) ===")
    static_stats = _run_static_batching(
        target_adapter,
        requests,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        static_batch_size=args.max_batch_size,
        eos_token_id=eos_id,
        device=device,
    )

    scheduler = ContinuousBatchScheduler(
        model=target_adapter,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_batch_size=args.max_batch_size,
        reserve_blocks=2,
        temperature=0.0,
    )
    torch.cuda.reset_peak_memory_stats(device)
    for prompt_toks, max_new in requests:
        scheduler.add_request(prompt_toks, max_new_tokens=max_new, eos_token_id=eos_id)
    cb_metrics = scheduler.run_until_complete()
    cb_peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    assert scheduler.kv_manager.num_free_blocks() == args.num_blocks
    assert scheduler.kv_manager.verify_invariants()

    print(
        f"{'Scheduler':<20} | {'Tok/s':>8} | {'p50/p95 TTFT (ms)':>19} | "
        f"{'p50/p95 TPOT (ms)':>19} | {'Peak VRAM (MB)':>14} | {'Wasted Slots':>12}"
    )
    print("-" * 106)
    print(
        f"{'Static Batching':<20} | {static_stats['throughput_tok_s']:>8.2f} | "
        f"{static_stats['p50_ttft_ms']:>8.1f} / {static_stats['p95_ttft_ms']:<8.1f} | "
        f"{static_stats['p50_tpot_ms']:>8.1f} / {static_stats['p95_tpot_ms']:<8.1f} | "
        f"{static_stats['peak_vram_mb']:>14.2f} | {static_stats['wasted_decode_slots']:>12d}"
    )
    print(
        f"{'Continuous Batching':<20} | {cb_metrics.throughput_tok_s:>8.2f} | "
        f"{cb_metrics.p50_ttft_ms:>8.1f} / {cb_metrics.p95_ttft_ms:<8.1f} | "
        f"{cb_metrics.p50_tpot_ms:>8.1f} / {cb_metrics.p95_tpot_ms:<8.1f} | "
        f"{cb_peak_vram:>14.2f} | {cb_metrics.wasted_decode_slots:>12d}"
    )

    # Free target KV pool before loading draft model for Benchmark 2
    del scheduler
    torch.cuda.empty_cache()

    # =====================================================================
    # Benchmark 2: Speculative Failure-Mode & Batch Crossover Sweep
    # =====================================================================
    draft_adapter = HFPagedModelAdapter.from_pretrained(
        args.draft_model, device=device, dtype=torch.float16, load_in_4bit=False
    )
    bench2_blocks = max(args.num_blocks, 384)
    spec_engine = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=bench2_blocks,
        draft_num_blocks=bench2_blocks,
        block_size=args.block_size,
    )

    # Warmup speculative kernels
    warm_ids = torch.tensor([_encode_chat(tokenizer, "Hello")], dtype=torch.int64, device=device)
    _ = spec_engine.generate(warm_ids, max_new_tokens=16, lookahead_k=args.lookahead_k, temperature=0.0, eos_token_id=eos_id)

    regimes = [
        ("High-Accept (Python Code)", CODE_PROMPT, 0.0),
        ("Low-Accept (High Entropy)", HIGH_ENTROPY_PROMPT, 1.0),
    ]

    print(f"\n=== Benchmark 2A: Speculative Failure-Mode Comparison (K={args.lookahead_k} vs K=0, B=1) ===")
    print(f"{'Regime':<26} | {'K':>4} | {'Tok/s':>8} | {'TPOT (ms)':>10} | {'alpha':>7} | {'Speedup':>8}")
    print("-" * 78)

    measured_alphas: dict[str, float] = {}
    for label, prompt_txt, temp in regimes:
        p_ids = torch.tensor([_encode_chat(tokenizer, prompt_txt)], dtype=torch.int64, device=device)
        gen0 = torch.Generator(device=device).manual_seed(42)
        base_res = spec_engine.generate(
            p_ids, max_new_tokens=args.spec_tokens, lookahead_k=0, temperature=temp, eos_token_id=eos_id, generator=gen0
        )
        gen5 = torch.Generator(device=device).manual_seed(42)
        spec_res = spec_engine.generate(
            p_ids, max_new_tokens=args.spec_tokens, lookahead_k=args.lookahead_k, temperature=temp, eos_token_id=eos_id, generator=gen5
        )
        measured_alphas[label] = spec_res.acceptance_rate
        speedup = spec_res.tokens_per_sec / max(base_res.tokens_per_sec, 1e-9)

        print(
            f"{label:<26} | {'base':>4} | {base_res.tokens_per_sec:>8.2f} | "
            f"{base_res.tpot_ms:>10.2f} | {'n/a':>7} | {'1.00x':>8}"
        )
        print(
            f"{label:<26} | {args.lookahead_k:>4} | {spec_res.tokens_per_sec:>8.2f} | "
            f"{spec_res.tpot_ms:>10.2f} | {spec_res.acceptance_rate:>7.3f} | {speedup:>7.2f}x"
        )

    # Batch-scaling crossover sweep using real T4 forward_step kernel timings
    print(f"\n=== Benchmark 2B: Batch Scaling & Compute-Bound Crossover Sweep (K={args.lookahead_k}, ctx=256) ===")
    alpha_hi = measured_alphas["High-Accept (Python Code)"]
    alpha_lo = measured_alphas["Low-Accept (High Entropy)"]

    def expected_tokens_per_round(alpha: float, k: int) -> float:
        if alpha >= 0.9999:
            return float(k + 1)
        return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)

    e_hi = expected_tokens_per_round(alpha_hi, args.lookahead_k)
    e_lo = expected_tokens_per_round(alpha_lo, args.lookahead_k)

    print(
        f"{'Batch':>5} | {'T_tgt(1) ms':>11} | {'T_tgt(K+1) ms':>13} | {'T_dft(1) ms':>11} | "
        f"{'Hi-alpha Speedup':>16} | {'Lo-alpha Speedup':>16}"
    )
    print("-" * 86)

    crossover_hi: int | None = None
    for bsz in [1, 2, 4, 8, 16]:
        t_tgt_1 = _time_forward_step(target_adapter, spec_engine.target_kv_cache, bsz, 1, 256, device)
        t_tgt_k = _time_forward_step(target_adapter, spec_engine.target_kv_cache, bsz, args.lookahead_k + 1, 256, device)
        t_dft_1 = _time_forward_step(draft_adapter, spec_engine.draft_kv_cache, bsz, 1, 256, device)

        round_ms = args.lookahead_k * t_dft_1 + t_tgt_k
        spd_hi = (e_hi * t_tgt_1) / round_ms
        spd_lo = (e_lo * t_tgt_1) / round_ms
        if crossover_hi is None and spd_hi < 1.0:
            crossover_hi = bsz

        print(
            f"{bsz:>5} | {t_tgt_1:>11.2f} | {t_tgt_k:>13.2f} | {t_dft_1:>11.2f} | "
            f"{spd_hi:>15.2f}x | {spd_lo:>15.2f}x"
        )

    if crossover_hi is not None:
        print(f"\nEmpirical speculative crossover point (High-Accept): batch_size >= {crossover_hi} switches from speedup to slowdown.")
    else:
        print("\nEmpirical speculative speedup remained >= 1.0x up to batch_size=16 for High-Accept prompts.")


if __name__ == "__main__":
    main()
