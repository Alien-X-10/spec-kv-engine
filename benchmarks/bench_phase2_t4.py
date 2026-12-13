from __future__ import annotations

import argparse
import statistics
import sys

import torch

from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter
from spec_kv.speculative.engine import SpeculativeEngine


DEFAULT_PROMPT = (
    "Explain how paged KV-cache memory management and speculative decoding reduce "
    "memory bandwidth bottlenecks during autoregressive LLM inference on a 16 GB GPU."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Colab T4 End-to-End Speculative Decoding Benchmark")
    parser.add_argument(
        "--target-model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        help="Target causal LM (GPTQ-Int4 or AWQ recommended for 16 GB T4)",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="FP16 draft causal LM",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--lookaheads", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA GPU not available; skipping Phase 2 T4 benchmark.", file=sys.stderr)
        sys.exit(1)

    from transformers import AutoTokenizer

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    print(f"GPU: {gpu_name} (SM {cap[0]}.{cap[1]})")
    print(f"Target: {args.target_model}")
    print(f"Draft : {args.draft_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    prompt_ids = tokenizer.encode(args.prompt, return_tensors="pt").to(device)
    eos_id = tokenizer.eos_token_id

    target_adapter = HFPagedModelAdapter.from_pretrained(
        args.target_model, device=device, dtype=torch.float16
    )
    draft_adapter = HFPagedModelAdapter.from_pretrained(
        args.draft_model, device=device, dtype=torch.float16
    )

    engine = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=args.num_blocks,
        draft_num_blocks=args.num_blocks,
        block_size=args.block_size,
    )
    print(
        f"INT8 KV Pool VRAM: Target={engine.target_kv_cache.memory_footprint_mb():.2f} MB, "
        f"Draft={engine.draft_kv_cache.memory_footprint_mb():.2f} MB "
        f"({args.num_blocks} blocks x {args.block_size} tokens)"
    )

    # Warmup (triggers Triton JIT compilation on SM 7.5 before timed runs)
    _ = engine.generate(
        prompt_ids,
        max_new_tokens=16,
        lookahead_k=args.lookaheads[0],
        temperature=args.temperature,
        eos_token_id=eos_id,
    )
    _ = engine.generate(
        prompt_ids,
        max_new_tokens=16,
        lookahead_k=0,
        temperature=args.temperature,
        eos_token_id=eos_id,
    )

    sweep_k = [0] + [k for k in args.lookaheads if k > 0]
    baseline_tps: float | None = None

    print("\n=== Phase 2 End-to-End Speculative Decoding Benchmark ===")
    print(
        f"{'K':>4} | {'Tokens/sec':>11} | {'TPOT (ms)':>10} | {'alpha':>8} | "
        f"{'Speedup':>8} | {'Peak VRAM (MB)':>15}"
    )
    print("-" * 70)

    for k in sweep_k:
        tps_runs: list[float] = []
        tpot_runs: list[float] = []
        alpha_runs: list[float] = []
        peak_vram_mb = 0.0

        for run_idx in range(args.repeats):
            torch.cuda.reset_peak_memory_stats(device)
            gen = torch.Generator(device=device).manual_seed(42 + run_idx)
            res = engine.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                lookahead_k=k,
                temperature=args.temperature,
                eos_token_id=eos_id,
                generator=gen,
            )
            engine.assert_invariants()
            assert engine.target_kv_manager.num_free_blocks() == args.num_blocks
            assert engine.draft_kv_manager.num_free_blocks() == args.num_blocks

            tps_runs.append(res.tokens_per_sec)
            tpot_runs.append(res.tpot_ms)
            alpha_runs.append(res.acceptance_rate)
            peak_vram_mb = max(
                peak_vram_mb,
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0),
            )

        med_tps = statistics.median(tps_runs)
        med_tpot = statistics.median(tpot_runs)
        med_alpha = statistics.median(alpha_runs) if k > 0 else 0.0
        if k == 0:
            baseline_tps = med_tps
        speedup = (med_tps / baseline_tps) if baseline_tps else 1.0
        label = "base" if k == 0 else str(k)
        alpha_str = "   n/a  " if k == 0 else f"{med_alpha:>8.3f}"

        print(
            f"{label:>4} | {med_tps:>11.2f} | {med_tpot:>10.2f} | {alpha_str} | "
            f"{speedup:>7.2f}x | {peak_vram_mb:>15.2f}"
        )


if __name__ == "__main__":
    main()
