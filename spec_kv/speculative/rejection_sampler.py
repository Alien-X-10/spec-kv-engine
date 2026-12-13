from __future__ import annotations

from typing import NamedTuple

import torch


class SpeculativeVerifyResult(NamedTuple):
    """Result of exact lossless speculative verification across a batch."""

    accepted_tokens: list[torch.Tensor]
    num_draft_accepted: torch.Tensor


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert raw logits [..., vocab_size] to normalized float32 probabilities."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    if temperature == 0.0:
        probs = torch.zeros(logits.shape, dtype=torch.float32, device=logits.device)
        idx = logits.argmax(dim=-1, keepdim=True)
        probs.scatter_(-1, idx, 1.0)
        return probs

    scaled = logits.to(torch.float32) / float(temperature)
    vocab_size = scaled.shape[-1]

    if 0 < top_k < vocab_size:
        top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = top_vals[..., -1:]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_sorted = (cum_probs - sorted_probs) > top_p
        remove_sorted[..., 0] = False
        remove_mask = torch.zeros_like(remove_sorted).scatter_(-1, sorted_indices, remove_sorted)
        scaled = scaled.masked_fill(remove_mask, float("-inf"))

    return torch.softmax(scaled, dim=-1)


def _devices_equal(d1: torch.device, d2: torch.device) -> bool:
    if d1.type != d2.type:
        return False
    if d1.type == "cuda":
        return (d1.index or 0) == (d2.index or 0)
    return (d1.index or 0) == (d2.index or 0)


def _normalize_probs_safe(probs: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(probs, min=0.0)
    sums = clamped.sum(dim=-1, keepdim=True)
    vocab_size = clamped.shape[-1]
    uniform = torch.full_like(clamped, 1.0 / float(vocab_size))
    return torch.where(sums > 0.0, clamped / torch.clamp(sums, min=1e-12), uniform)


def speculative_verify(
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> SpeculativeVerifyResult:
    """Exact lossless speculative verification and residual resampling (Leviathan et al. / Chen et al.).

    Args:
        draft_token_ids: [batch, K] int64 drafted token IDs.
        draft_probs: [batch, K, vocab_size] float32 normalized draft probabilities q(x).
        target_probs: [batch, K + 1, vocab_size] float32 normalized target probabilities p(x).
        generator: Optional torch.Generator matching input tensor device.

    Returns:
        SpeculativeVerifyResult(accepted_tokens, num_draft_accepted):
            - accepted_tokens: list of length batch; entry b is 1D int64 tensor of
              draft_token_ids[b, :m] + [t_corr or t_bonus] of length m + 1.
            - num_draft_accepted: [batch] int64 tensor with values m in [0, K].
    """
    if draft_token_ids.ndim != 2:
        raise ValueError(f"draft_token_ids must be 2D [batch, K], got {draft_token_ids.shape}")
    if draft_probs.ndim != 3:
        raise ValueError(f"draft_probs must be 3D [batch, K, vocab_size], got {draft_probs.shape}")
    if target_probs.ndim != 3:
        raise ValueError(f"target_probs must be 3D [batch, K+1, vocab_size], got {target_probs.shape}")

    batch, lookahead = draft_token_ids.shape
    if draft_probs.shape[:2] != (batch, lookahead):
        raise ValueError(
            f"draft_probs shape {draft_probs.shape} incompatible with draft_token_ids {(batch, lookahead)}"
        )
    vocab_size = draft_probs.shape[2]
    if target_probs.shape != (batch, lookahead + 1, vocab_size):
        raise ValueError(
            f"target_probs shape {target_probs.shape} must be {(batch, lookahead + 1, vocab_size)}"
        )

    device = draft_token_ids.device
    if not _devices_equal(draft_probs.device, device) or not _devices_equal(target_probs.device, device):
        raise ValueError("All input tensors to speculative_verify must be on the same device")
    if generator is not None and not _devices_equal(generator.device, device):
        raise ValueError(f"generator device {generator.device} != tensor device {device}")

    draft_ids = draft_token_ids.to(torch.int64)
    q = draft_probs.to(torch.float32)
    p = target_probs.to(torch.float32)

    if batch == 0:
        return SpeculativeVerifyResult(
            accepted_tokens=[],
            num_draft_accepted=torch.empty((0,), dtype=torch.int64, device=device),
        )

    if lookahead == 0:
        bonus_probs = _normalize_probs_safe(p[:, 0, :])
        bonus_tokens = torch.multinomial(bonus_probs, num_samples=1, generator=generator).squeeze(-1)
        accepted = [bonus_tokens[b : b + 1] for b in range(batch)]
        return SpeculativeVerifyResult(
            accepted_tokens=accepted,
            num_draft_accepted=torch.zeros((batch,), dtype=torch.int64, device=device),
        )

    # 1. Acceptance test for i = 0 .. K - 1
    p_x = torch.gather(p[:, :lookahead, :], dim=-1, index=draft_ids.unsqueeze(-1)).squeeze(-1)
    q_x = torch.gather(q, dim=-1, index=draft_ids.unsqueeze(-1)).squeeze(-1)
    ratios = torch.clamp(p_x / torch.clamp(q_x, min=1e-12), max=1.0)

    u = torch.rand((batch, lookahead), dtype=torch.float32, device=device, generator=generator)
    accept_mask = u < ratios  # [batch, K]

    all_accepted = accept_mask.all(dim=1)
    first_rej = (~accept_mask).to(torch.int64).argmax(dim=1)
    num_draft_accepted = torch.where(
        all_accepted,
        torch.full((batch,), lookahead, dtype=torch.int64, device=device),
        first_rej,
    )

    # 2. Residual resampling on first rejection i, or bonus sampling from p[:, K] if all K accepted
    batch_idx = torch.arange(batch, dtype=torch.int64, device=device)
    p_sel = p[batch_idx, num_draft_accepted]  # [batch, vocab_size]
    q_sel = q[batch_idx, torch.clamp(num_draft_accepted, max=lookahead - 1)]  # [batch, vocab_size]

    residual = torch.clamp(p_sel - q_sel, min=0.0)
    res_sum = residual.sum(dim=-1, keepdim=True)
    use_residual = (~all_accepted).unsqueeze(-1) & (res_sum > 1e-8)

    sampling_probs = torch.where(
        use_residual,
        residual / torch.clamp(res_sum, min=1e-12),
        _normalize_probs_safe(p_sel),
    )
    sampling_probs = _normalize_probs_safe(sampling_probs)

    next_tokens = torch.multinomial(sampling_probs, num_samples=1, generator=generator).squeeze(-1)

    accepted_tokens = [
        torch.cat((draft_ids[b, :n], next_tokens[b : b + 1]), dim=0)
        for b, n in enumerate(num_draft_accepted.tolist())
    ]
    return SpeculativeVerifyResult(
        accepted_tokens=accepted_tokens,
        num_draft_accepted=num_draft_accepted,
    )
