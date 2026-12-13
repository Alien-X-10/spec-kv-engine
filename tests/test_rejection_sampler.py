from __future__ import annotations

import math

import pytest
import torch

from spec_kv.speculative.rejection_sampler import logits_to_probs, speculative_verify


def _chi2_survival(chi2_val: float, df: int) -> float:
    """Compute upper-tail chi-square p-value Q(df/2, chi2/2) using standard series/CF without scipy."""
    if chi2_val <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * chi2_val
    if x < a + 1.0:
        # Series representation for lower incomplete gamma P(a, x), return 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        log_pref = a * math.log(x) - x - math.lgamma(a)
        p_lower = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Continued fraction (Lentz's method) for upper incomplete gamma Q(a, x)
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    log_pref = a * math.log(x) - x - math.lgamma(a)
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def _tvd(p: torch.Tensor, q: torch.Tensor) -> float:
    return 0.5 * float(torch.abs(p - q).sum().item())


def test_greedy_exact_match_and_mismatch() -> None:
    vocab_size = 16
    k = 4
    # Target wants tokens [3, 7, 1, 9, 12]
    target_ids = [3, 7, 1, 9, 12]
    target_probs = torch.zeros((1, k + 1, vocab_size), dtype=torch.float32)
    for step, tid in enumerate(target_ids):
        target_probs[0, step, tid] = 1.0

    # Case 1: Draft gets first 2 right, mismatches at index 2
    draft_ids = torch.tensor([[3, 7, 5, 9]], dtype=torch.int64)
    draft_probs = torch.zeros((1, k, vocab_size), dtype=torch.float32)
    for step, tid in enumerate(draft_ids[0].tolist()):
        draft_probs[0, step, tid] = 1.0

    accepted, num_acc = speculative_verify(draft_ids, draft_probs, target_probs)
    assert int(num_acc[0].item()) == 2
    assert accepted[0].tolist() == [3, 7, 1]

    # Case 2: All K draft tokens match -> bonus token emitted
    draft_ids_all = torch.tensor([[3, 7, 1, 9]], dtype=torch.int64)
    draft_probs_all = torch.zeros((1, k, vocab_size), dtype=torch.float32)
    for step, tid in enumerate(draft_ids_all[0].tolist()):
        draft_probs_all[0, step, tid] = 1.0

    accepted_all, num_acc_all = speculative_verify(draft_ids_all, draft_probs_all, target_probs)
    assert int(num_acc_all[0].item()) == 4
    assert accepted_all[0].tolist() == [3, 7, 1, 9, 12]


def test_zero_residual_fallback_and_k0() -> None:
    # Ensure K=0 cleanly samples bonus token directly from target_probs[:, 0]
    p0 = torch.tensor([[[0.0, 0.25, 0.75, 0.0]]], dtype=torch.float32)
    d_ids = torch.empty((1, 0), dtype=torch.int64)
    d_probs = torch.empty((1, 0, 4), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(7)
    accepted, num_acc = speculative_verify(d_ids, d_probs, p0, generator=gen)
    assert int(num_acc[0].item()) == 0
    assert accepted[0].shape == (1,)
    assert int(accepted[0][0].item()) in (1, 2)

    # Ensure logits_to_probs handles temperature=0 and positive temperature
    logits = torch.tensor([[1.0, 3.0, -2.0]], dtype=torch.float32)
    greedy = logits_to_probs(logits, temperature=0.0)
    assert greedy.tolist() == [[0.0, 1.0, 0.0]]
    soft = logits_to_probs(logits, temperature=0.7)
    assert torch.isclose(soft.sum(), torch.tensor(1.0))


def test_monte_carlo_first_token_marginal_20k() -> None:
    """20,000-trial Monte Carlo test proving first emitted token matches p_0 (TVD < 0.02 + chi2)."""
    torch.manual_seed(2026)
    vocab_size = 32
    k = 4
    num_trials = 20_000

    # Generate distinct synthetic target p and draft q distributions
    p_logits = torch.randn((k + 1, vocab_size), dtype=torch.float32) * 1.4
    q_logits = torch.randn((k, vocab_size), dtype=torch.float32) * 1.4
    p_dist = torch.softmax(p_logits, dim=-1)  # [K+1, 32]
    q_dist = torch.softmax(q_logits, dim=-1)  # [K, 32]

    gen = torch.Generator(device="cpu").manual_seed(12345)

    # Sample K draft tokens per trial independently from q_dist
    q_expanded = q_dist.unsqueeze(0).expand(num_trials, k, vocab_size).reshape(-1, vocab_size)
    draft_ids = torch.multinomial(q_expanded, num_samples=1, generator=gen).reshape(num_trials, k)

    draft_probs = q_dist.unsqueeze(0).expand(num_trials, k, vocab_size)
    target_probs = p_dist.unsqueeze(0).expand(num_trials, k + 1, vocab_size)

    accepted_list, _ = speculative_verify(draft_ids, draft_probs, target_probs, generator=gen)
    first_tokens = torch.tensor([int(t[0].item()) for t in accepted_list], dtype=torch.int64)

    counts = torch.bincount(first_tokens, minlength=vocab_size).to(torch.float64)
    emp_probs = counts / float(num_trials)
    expected_probs = p_dist[0].to(torch.float64)

    tvd = _tvd(emp_probs, expected_probs)
    assert tvd < 0.02, f"First-token TVD too high: {tvd:.5f} >= 0.02"

    # Pool bins with expected count < 5 for rigorous Pearson chi-square test
    expected_counts = expected_probs * float(num_trials)
    major_mask = expected_counts >= 5.0
    obs_major = counts[major_mask].tolist()
    exp_major = expected_counts[major_mask].tolist()
    if (~major_mask).any():
        obs_major.append(float(counts[~major_mask].sum().item()))
        exp_major.append(float(expected_counts[~major_mask].sum().item()))

    chi2 = sum(((o - e) ** 2) / e for o, e in zip(obs_major, exp_major) if e > 0)
    df = max(1, len(obs_major) - 1)
    p_value = _chi2_survival(chi2, df)
    assert p_value > 0.005, f"Chi-square goodness-of-fit failed: chi2={chi2:.2f}, df={df}, p={p_value:.5f}"


def test_monte_carlo_joint_sequence_distribution_20k() -> None:
    """20,000-trial Monte Carlo test proving joint sequence distribution over vocab=32, K=4 matches p."""
    vocab_size = 32
    k = 4
    num_trials = 20_000
    gen = torch.Generator(device="cpu").manual_seed(98765)

    # Build an autoregressive Markov target transition matrix P[state, next_tok] over vocab=32
    # where each state branches between two next tokens (65% / 35%), while mismatched draft Q
    # shifts mass and adds a decoy token outside P's support to trigger frequent rejections.
    P = torch.zeros((vocab_size, vocab_size), dtype=torch.float32)
    Q = torch.zeros((vocab_size, vocab_size), dtype=torch.float32)
    for s in range(vocab_size):
        a = (s * 3 + 1) % vocab_size
        b = (s * 5 + 7) % vocab_size
        if b == a:
            b = (a + 1) % vocab_size
        c = (s * 7 + 11) % vocab_size
        while c in (a, b):
            c = (c + 1) % vocab_size
        P[s, a] = 0.65
        P[s, b] = 0.35
        Q[s, a] = 0.35
        Q[s, b] = 0.50
        Q[s, c] = 0.15

    # Run batched speculative generation from initial state s_0 = 0 until every trial emits >= 4 tokens
    seq_len_target = 4
    sequences = torch.zeros((num_trials, 1), dtype=torch.int64)  # starts at token 0
    finished_seqs: list[list[int]] = [[] for _ in range(num_trials)]
    active_indices = list(range(num_trials))
    cur_states = torch.zeros((num_trials,), dtype=torch.int64)

    while active_indices:
        act_t = torch.tensor(active_indices, dtype=torch.int64)
        m = len(active_indices)
        states = cur_states[act_t]

        # Autoregressively draft K=4 tokens from Q
        draft_ids = torch.empty((m, k), dtype=torch.int64)
        draft_probs = torch.empty((m, k, vocab_size), dtype=torch.float32)
        d_state = states
        for step in range(k):
            q_step = Q[d_state]
            draft_probs[:, step, :] = q_step
            tok = torch.multinomial(q_step, num_samples=1, generator=gen).squeeze(-1)
            draft_ids[:, step] = tok
            d_state = tok

        # Target evaluates [states, d_0, d_1, d_2, d_3] in parallel
        target_probs = torch.empty((m, k + 1, vocab_size), dtype=torch.float32)
        target_probs[:, 0, :] = P[states]
        for step in range(k):
            target_probs[:, step + 1, :] = P[draft_ids[:, step]]

        accepted_list, _ = speculative_verify(draft_ids, draft_probs, target_probs, generator=gen)

        next_active: list[int] = []
        for local_i, global_i in enumerate(active_indices):
            emitted = accepted_list[local_i].tolist()
            finished_seqs[global_i].extend(emitted)
            if len(finished_seqs[global_i]) >= seq_len_target:
                finished_seqs[global_i] = finished_seqs[global_i][:seq_len_target]
            else:
                cur_states[global_i] = finished_seqs[global_i][-1]
                next_active.append(global_i)
        active_indices = next_active

    # Compute exact analytical joint probabilities for all reachable 4-token trajectories from state 0
    exact_joint: dict[tuple[int, int, int, int], float] = {}
    for t1 in torch.nonzero(P[0] > 0, as_tuple=False).squeeze(-1).tolist():
        p1 = float(P[0, t1].item())
        for t2 in torch.nonzero(P[t1] > 0, as_tuple=False).squeeze(-1).tolist():
            p2 = p1 * float(P[t1, t2].item())
            for t3 in torch.nonzero(P[t2] > 0, as_tuple=False).squeeze(-1).tolist():
                p3 = p2 * float(P[t2, t3].item())
                for t4 in torch.nonzero(P[t3] > 0, as_tuple=False).squeeze(-1).tolist():
                    p4 = p3 * float(P[t3, t4].item())
                    exact_joint[(t1, t2, t3, t4)] = exact_joint.get((t1, t2, t3, t4), 0.0) + p4

    emp_counts: dict[tuple[int, int, int, int], int] = {}
    for seq in finished_seqs:
        key = (seq[0], seq[1], seq[2], seq[3])
        assert key in exact_joint, f"Speculative sampler emitted zero-probability trajectory {key}"
        emp_counts[key] = emp_counts.get(key, 0) + 1

    all_keys = sorted(exact_joint.keys())
    emp_vec = torch.tensor([emp_counts.get(key, 0) / float(num_trials) for key in all_keys], dtype=torch.float64)
    exp_vec = torch.tensor([exact_joint[key] for key in all_keys], dtype=torch.float64)

    joint_tvd = _tvd(emp_vec, exp_vec)
    assert joint_tvd < 0.02, f"Joint 4-token sequence TVD too high: {joint_tvd:.5f} >= 0.02"

    exp_counts = exp_vec * float(num_trials)
    obs_counts = torch.tensor([emp_counts.get(key, 0) for key in all_keys], dtype=torch.float64)
    chi2 = float((((obs_counts - exp_counts) ** 2) / exp_counts).sum().item())
    p_value = _chi2_survival(chi2, len(all_keys) - 1)
    assert p_value > 0.005, f"Joint chi-square failed: chi2={chi2:.2f}, df={len(all_keys)-1}, p={p_value:.5f}"


def test_device_normalization_helper() -> None:
    from spec_kv.speculative.rejection_sampler import _devices_equal

    assert _devices_equal(torch.device("cuda"), torch.device("cuda:0"))
    assert _devices_equal(torch.device("cuda:0"), torch.device("cuda"))
    assert not _devices_equal(torch.device("cuda:0"), torch.device("cuda:1"))
    assert _devices_equal(torch.device("cpu"), torch.device("cpu:0"))
    assert not _devices_equal(torch.device("cpu"), torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_generator_device_normalization() -> None:
    device = torch.device("cuda:0")
    draft_ids = torch.tensor([[1, 2]], dtype=torch.int64, device=device)
    draft_probs = torch.full((1, 2, 8), 1.0 / 8.0, dtype=torch.float32, device=device)
    target_probs = torch.full((1, 3, 8), 1.0 / 8.0, dtype=torch.float32, device=device)
    gen = torch.Generator(device="cuda").manual_seed(42)

    accepted, num_acc = speculative_verify(draft_ids, draft_probs, target_probs, generator=gen)
    assert len(accepted) == 1
    assert 0 <= int(num_acc[0].item()) <= 2
