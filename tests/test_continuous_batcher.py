from __future__ import annotations

import torch

from spec_kv.scheduler import ContinuousBatchScheduler, RequestStatus
from spec_kv.speculative.engine import SpeculativeEngine
from tests.test_speculative_rollback import MockPagedCausalLM


def test_dynamic_join_leave_heterogeneous_parity() -> None:
    """12 heterogeneous requests verify exact greedy parity against single-request baseline and 0 leaks."""
    model = MockPagedCausalLM(vocab_size=48, num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16, seed=17)
    block_size = 4
    total_blocks = 128

    # Compute independent single-request greedy baselines
    base_engine = SpeculativeEngine(
        target_model=model,
        draft_model=model,
        target_num_blocks=64,
        draft_num_blocks=64,
        block_size=block_size,
    )

    specs = [
        ([1, 5, 9], 4, None),
        ([2, 6, 10, 14, 18], 12, None),
        ([3, 7, 11, 15, 19, 23, 27], 25, None),
        ([4, 8, 12], 7, None),
        ([9, 1, 4, 16, 22, 30, 31, 32, 33], 48, None),
        ([11, 22, 33, 44], 16, None),
        ([0, 3, 6, 9, 12], 9, None),
        ([15, 14, 13, 12, 11, 10], 33, None),
        ([7, 17, 27, 37], 5, None),
        ([8, 18, 28, 38, 40, 41], 21, None),
        ([10, 20, 30], 40, None),
        ([5, 15, 25, 35, 45, 2, 12], 19, None),
    ]

    expected_outputs: list[list[int]] = []
    for prompt, max_new, eos_id in specs:
        res = base_engine.generate(
            torch.tensor([prompt], dtype=torch.int64),
            max_new_tokens=max_new,
            lookahead_k=0,
            temperature=0.0,
            eos_token_id=eos_id,
        )
        expected_outputs.append(res.generated_ids[0].tolist())

    scheduler = ContinuousBatchScheduler(
        model=model,
        num_blocks=total_blocks,
        block_size=block_size,
        max_batch_size=5,
        reserve_blocks=2,
        temperature=0.0,
    )
    reqs = [
        scheduler.add_request(prompt, max_new_tokens=max_new, eos_token_id=eos_id)
        for prompt, max_new, eos_id in specs
    ]

    metrics = scheduler.run_until_complete()

    assert metrics.completed_requests == 12
    assert metrics.total_requests == 12
    assert metrics.peak_batch_size == 5
    assert metrics.num_preemptions == 0
    assert scheduler.kv_manager.num_free_blocks() == total_blocks
    assert scheduler.kv_manager.num_active_blocks() == 0
    assert scheduler.kv_manager.verify_invariants()

    for req, exp in zip(reqs, expected_outputs):
        assert req.status == RequestStatus.FINISHED
        assert req.generated_ids == exp
        assert req.first_token_step is not None
        assert req.finish_step is not None
        assert req.ttft_ms is not None and req.tpot_ms is not None and req.e2e_latency_ms is not None


def test_immediate_slot_release_and_eos_backfill() -> None:
    """Short/EOS requests release blocks on their exact completion step and waiting requests backfill."""
    model = MockPagedCausalLM(vocab_size=32, seed=99)
    block_size = 4
    total_blocks = 32

    scheduler = ContinuousBatchScheduler(
        model=model,
        num_blocks=total_blocks,
        block_size=block_size,
        max_batch_size=2,
        reserve_blocks=1,
        temperature=0.0,
    )

    r_short = scheduler.add_request([1, 2, 3, 4], max_new_tokens=3)
    r_long = scheduler.add_request([5, 6, 7, 8], max_new_tokens=15)
    r_waiting = scheduler.add_request([9, 10, 11, 12], max_new_tokens=6)

    # Step 1: admit & prefill r_short and r_long (1 token each); r_waiting stays WAITING due to max_batch_size=2
    scheduler.step()
    assert r_short.status == RequestStatus.RUNNING
    assert r_long.status == RequestStatus.RUNNING
    assert r_waiting.status == RequestStatus.WAITING

    # Step 2: decode step -> 2 tokens each
    scheduler.step()
    assert r_short.num_generated == 2

    # Step 3: r_short hits max_new_tokens=3, immediately frees its KV blocks, and r_waiting backfills in same step!
    finished_step3 = scheduler.step()
    assert r_short in finished_step3
    assert r_short.status == RequestStatus.FINISHED
    assert not scheduler.kv_manager.has_sequence(r_short.seq_id)
    assert r_waiting.status == RequestStatus.RUNNING
    assert r_waiting.num_generated == 1

    scheduler.run_until_complete()
    assert r_long.status == RequestStatus.FINISHED
    assert r_waiting.status == RequestStatus.FINISHED
    assert scheduler.kv_manager.num_free_blocks() == total_blocks
    assert scheduler.kv_manager.verify_invariants()


def test_tight_vram_preemption_and_exact_recovery() -> None:
    """Constrained num_blocks triggers preemption without OOM, leaks zero blocks, and preserves exact tokens."""
    model = MockPagedCausalLM(vocab_size=40, seed=55)
    block_size = 4
    # Each request reaches prompt(8) + gen(20) = 28 tokens -> 7 blocks.
    # 5 concurrent requests would need 35 blocks, so total_blocks=18 forces preemption!
    total_blocks = 18

    base_engine = SpeculativeEngine(
        target_model=model,
        draft_model=model,
        target_num_blocks=32,
        draft_num_blocks=32,
        block_size=block_size,
    )
    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [2, 4, 6, 8, 10, 12, 14, 16],
        [3, 6, 9, 12, 15, 18, 21, 24],
        [4, 8, 12, 16, 20, 24, 28, 32],
        [5, 10, 15, 20, 25, 30, 35, 1],
    ]
    max_new = 20
    expected = [
        base_engine.generate(torch.tensor([p], dtype=torch.int64), max_new_tokens=max_new, lookahead_k=0).generated_ids[0].tolist()
        for p in prompts
    ]

    scheduler = ContinuousBatchScheduler(
        model=model,
        num_blocks=total_blocks,
        block_size=block_size,
        max_batch_size=5,
        reserve_blocks=0,
        temperature=0.0,
    )
    reqs = [scheduler.add_request(p, max_new_tokens=max_new) for p in prompts]

    metrics = scheduler.run_until_complete()
    assert metrics.completed_requests == len(prompts)
    assert metrics.num_preemptions > 0, "Expected tight VRAM to trigger at least one preemption"
    assert scheduler.kv_manager.num_free_blocks() == total_blocks
    assert scheduler.kv_manager.num_active_blocks() == 0
    assert scheduler.kv_manager.verify_invariants()

    for req, exp in zip(reqs, expected):
        assert req.status == RequestStatus.FINISHED
        assert req.generated_ids == exp


def test_continuous_vs_static_padding_efficiency() -> None:
    """Continuous batching executes strictly fewer decode slots (0 padding waste) than static batching."""
    model = MockPagedCausalLM(vocab_size=32, seed=7)
    lengths = [4, 4, 4, 6, 8, 8, 12, 16, 20, 24, 40, 48]

    scheduler = ContinuousBatchScheduler(
        model=model,
        num_blocks=256,
        block_size=4,
        max_batch_size=12,
        reserve_blocks=2,
        temperature=0.0,
    )
    for idx, max_new in enumerate(lengths):
        scheduler.add_request([1 + idx, 2, 3, 4], max_new_tokens=max_new)

    metrics = scheduler.run_until_complete()

    # In continuous batching, each request does 1 prefill token + (max_new - 1) decode slots -> 0 wasted slots.
    expected_active_decode_slots = sum(m - 1 for m in lengths)
    # In static batching (batch=12), every sequence executes max(lengths) - 1 = 47 decode slots.
    static_total_decode_slots = len(lengths) * (max(lengths) - 1)
    static_wasted_slots = sum(max(lengths) - m for m in lengths)

    assert metrics.wasted_decode_slots == 0
    assert metrics.total_decode_slots == expected_active_decode_slots
    assert metrics.total_decode_slots < static_total_decode_slots
    assert static_wasted_slots > 0
    assert scheduler.kv_manager.num_free_blocks() == 256
    assert scheduler.kv_manager.verify_invariants()
