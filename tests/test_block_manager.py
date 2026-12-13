from __future__ import annotations

import random

import pytest

from _spec_kv_cpp import PagedBlockManager


def ceil_div(a: int, b: int) -> int:
    return 0 if a <= 0 else (a + b - 1) // b


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        PagedBlockManager(-1, 16)
    with pytest.raises(ValueError):
        PagedBlockManager(16, 0)
    with pytest.raises(ValueError):
        PagedBlockManager(16, -4)

    empty_mgr = PagedBlockManager(0, 16)
    assert empty_mgr.total_blocks() == 0
    assert empty_mgr.block_size() == 16
    assert empty_mgr.num_free_blocks() == 0
    assert empty_mgr.num_active_blocks() == 0
    assert empty_mgr.verify_invariants()
    assert empty_mgr.reserve_speculative(1, 1) is False
    assert empty_mgr.verify_invariants()


def test_lifo_block_reuse() -> None:
    bm = PagedBlockManager(total_blocks=8, block_size=4)
    assert bm.num_free_blocks() == 8
    assert bm.num_active_blocks() == 0
    assert bm.verify_invariants()

    # Initial LIFO pops yield blocks 0, 1, 2, 3
    assert bm.reserve_speculative(seq_id=1, num_draft_tokens=16) is True
    assert bm.get_block_table(1) == [0, 1, 2, 3]
    assert bm.num_free_blocks() == 4
    assert bm.num_active_blocks() == 4
    assert bm.verify_invariants()

    # Accept 5 tokens -> keep ceil_div(5, 4) = 2 blocks [0, 1], release 3 then 2 onto LIFO stack
    bm.commit_and_rollback(seq_id=1, num_accepted=5)
    assert bm.get_committed_len(1) == 5
    assert bm.get_speculative_len(1) == 5
    assert bm.get_block_table(1) == [0, 1]
    assert bm.num_free_blocks() == 6
    assert bm.num_active_blocks() == 2
    assert bm.verify_invariants()

    # Next allocations pop from LIFO stack: 2 was pushed last, so 2 comes out first, then 3
    assert bm.reserve_speculative(seq_id=2, num_draft_tokens=8) is True
    assert bm.get_block_table(2) == [2, 3]
    assert bm.verify_invariants()


def test_block_boundary_transitions() -> None:
    bm = PagedBlockManager(total_blocks=10, block_size=4)

    # Zero-draft reservation creates an empty sequence cleanly
    assert bm.reserve_speculative(seq_id=10, num_draft_tokens=0) is True
    assert bm.get_block_table(10) == []
    bm.commit_and_rollback(seq_id=10, num_accepted=0)
    assert bm.get_committed_len(10) == 0
    assert bm.verify_invariants()

    # Reserve 4 tokens (exact block boundary)
    assert bm.reserve_speculative(seq_id=10, num_draft_tokens=4) is True
    assert len(bm.get_block_table(10)) == 1
    bm.commit_and_rollback(seq_id=10, num_accepted=4)
    assert bm.get_committed_len(10) == 4
    assert len(bm.get_block_table(10)) == 1
    assert bm.verify_invariants()

    # Reserve 4 draft tokens at pos=4 -> needs 2 blocks; accept 0 -> rolls back to 1 block
    assert bm.reserve_speculative(seq_id=10, num_draft_tokens=4) is True
    assert len(bm.get_block_table(10)) == 2
    bm.commit_and_rollback(seq_id=10, num_accepted=0)
    assert bm.get_committed_len(10) == 4
    assert len(bm.get_block_table(10)) == 1
    assert bm.verify_invariants()

    # Reserve 5 draft tokens at pos=4 -> needs 3 blocks (ceil_div(9, 4)); accept 1 -> shrinks to 2 blocks
    assert bm.reserve_speculative(seq_id=10, num_draft_tokens=5) is True
    assert len(bm.get_block_table(10)) == 3
    bm.commit_and_rollback(seq_id=10, num_accepted=1)
    assert bm.get_committed_len(10) == 5
    assert len(bm.get_block_table(10)) == 2
    assert bm.verify_invariants()


def test_oom_does_not_mutate_state() -> None:
    bm = PagedBlockManager(total_blocks=3, block_size=4)

    # Reserve 2 blocks for seq 1 and commit 5 tokens (uses 2 blocks, 1 free left)
    assert bm.reserve_speculative(seq_id=1, num_draft_tokens=5) is True
    bm.commit_and_rollback(seq_id=1, num_accepted=5)
    bt_before = bm.get_block_table(1)
    assert bm.num_free_blocks() == 1

    # Brand new seq 2 needs 2 blocks (> 1 free): fails without inserting seq 2
    assert bm.reserve_speculative(seq_id=2, num_draft_tokens=8) is False
    assert bm.has_sequence(2) is False
    assert bm.num_free_blocks() == 1
    assert bm.num_active_blocks() == 2
    assert bm.verify_invariants()

    # Existing seq 1 at committed_len=5 needs 4 blocks for +8 draft tokens (2 extra > 1 free)
    assert bm.reserve_speculative(seq_id=1, num_draft_tokens=8) is False
    assert bm.get_committed_len(1) == 5
    assert bm.get_speculative_len(1) == 5
    assert bm.get_block_table(1) == bt_before
    assert bm.num_free_blocks() == 1
    assert bm.num_active_blocks() == 2
    assert bm.verify_invariants()


def test_validation_errors() -> None:
    bm = PagedBlockManager(total_blocks=4, block_size=4)

    with pytest.raises(ValueError):
        bm.reserve_speculative(1, -1)

    with pytest.raises(IndexError):
        bm.commit_and_rollback(999, 0)
    with pytest.raises(IndexError):
        bm.get_block_table(999)
    with pytest.raises(IndexError):
        bm.get_committed_len(999)

    assert bm.reserve_speculative(1, 3) is True
    with pytest.raises(ValueError):
        bm.commit_and_rollback(1, -1)
    with pytest.raises(ValueError):
        bm.commit_and_rollback(1, 4)

    # Failed commit_and_rollback leaves sequence intact
    assert bm.get_committed_len(1) == 0
    assert bm.get_speculative_len(1) == 3
    assert bm.verify_invariants()


def test_free_sequence_and_idempotency() -> None:
    bm = PagedBlockManager(total_blocks=6, block_size=4)
    assert bm.reserve_speculative(1, 10) is True
    assert bm.reserve_speculative(2, 6) is True
    assert bm.num_active_blocks() == 5
    assert bm.num_free_blocks() == 1
    assert bm.verify_invariants()

    bm.free_sequence(1)
    assert bm.has_sequence(1) is False
    assert bm.num_active_blocks() == 2
    assert bm.num_free_blocks() == 4
    assert bm.verify_invariants()

    # Idempotent free on already freed or unknown sequence
    bm.free_sequence(1)
    bm.free_sequence(42)
    assert bm.num_active_blocks() == 2
    assert bm.num_free_blocks() == 4
    assert bm.verify_invariants()

    bm.free_sequence(2)
    assert bm.num_active_blocks() == 0
    assert bm.num_free_blocks() == 6
    assert bm.verify_invariants()


def test_adversarial_100k_step_fuzzer() -> None:
    rng = random.Random(20260713)
    total_blocks = 96
    block_size = 16
    bm = PagedBlockManager(total_blocks=total_blocks, block_size=block_size)

    # Shadow state: seq_id -> committed_len
    shadow_committed: dict[int, int] = {}
    next_seq_id = 1

    for step in range(100_000):
        op_roll = rng.random()

        if not shadow_committed or (op_roll < 0.25 and len(shadow_committed) < 32):
            # Admit a new sequence with variable prompt length (1..64)
            seq_id = next_seq_id
            next_seq_id += 1
            prompt_len = rng.randint(1, 64)
            needed = ceil_div(prompt_len, block_size)
            free_before = bm.num_free_blocks()

            ok = bm.reserve_speculative(seq_id, prompt_len)
            if needed <= free_before:
                assert ok is True
                bm.commit_and_rollback(seq_id, prompt_len)
                shadow_committed[seq_id] = prompt_len
                assert bm.get_committed_len(seq_id) == prompt_len
                assert len(bm.get_block_table(seq_id)) == needed
            else:
                assert ok is False
                assert bm.has_sequence(seq_id) is False
                assert bm.num_free_blocks() == free_before

        elif op_roll < 0.85:
            # Speculative step on an active sequence: lookahead K in 1..8, accept in 0..K
            seq_id = rng.choice(list(shadow_committed.keys()))
            committed = shadow_committed[seq_id]
            lookahead_k = rng.randint(1, 8)
            cur_blocks = ceil_div(committed, block_size)
            needed_blocks = ceil_div(committed + lookahead_k, block_size)
            extra_blocks = needed_blocks - cur_blocks
            free_before = bm.num_free_blocks()

            ok = bm.reserve_speculative(seq_id, lookahead_k)
            if extra_blocks <= free_before:
                assert ok is True
                assert len(bm.get_block_table(seq_id)) == needed_blocks
                assert bm.num_free_blocks() == free_before - extra_blocks

                num_accepted = rng.randint(0, lookahead_k)
                bm.commit_and_rollback(seq_id, num_accepted)
                new_committed = committed + num_accepted
                shadow_committed[seq_id] = new_committed
                assert bm.get_committed_len(seq_id) == new_committed
                assert len(bm.get_block_table(seq_id)) == ceil_div(new_committed, block_size)
            else:
                # OOM pressure: state must remain completely untouched, then evict a victim
                assert ok is False
                assert bm.get_committed_len(seq_id) == committed
                assert len(bm.get_block_table(seq_id)) == cur_blocks
                assert bm.num_free_blocks() == free_before

                victim = rng.choice(list(shadow_committed.keys()))
                bm.free_sequence(victim)
                del shadow_committed[victim]

        else:
            # Explicit sequence eviction (including occasional non-existent seq_id checks)
            if rng.random() < 0.1:
                bm.free_sequence(999_999_999)
            else:
                victim = rng.choice(list(shadow_committed.keys()))
                bm.free_sequence(victim)
                del shadow_committed[victim]

        assert bm.verify_invariants(), f"Invariant violated at step {step}"

    # Final cleanup check
    for seq_id in list(shadow_committed.keys()):
        bm.free_sequence(seq_id)
        assert bm.verify_invariants()

    assert bm.num_free_blocks() == total_blocks
    assert bm.num_active_blocks() == 0
    assert bm.num_sequences() == 0
