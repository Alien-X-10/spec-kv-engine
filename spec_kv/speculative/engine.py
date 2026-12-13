from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import torch

from _spec_kv_cpp import PagedBlockManager
from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.speculative.rejection_sampler import _devices_equal, logits_to_probs, speculative_verify


@runtime_checkable
class PagedCausalLM(Protocol):
    """Protocol for target/draft models backed by Int8KVCachePool."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    device: torch.device

    def forward_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Int8KVCachePool,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Run one prefill, single-token decode, or multi-token verification step.

        Args:
            input_ids: [batch, step_len] int64 token IDs.
            position_ids: [batch, step_len] int64 token positions.
            kv_cache: Target or draft Int8KVCachePool to write new KV entries into and read history from.
            slot_mapping: [batch * step_len] int32 KV slot indices for the current step's tokens.
            block_tables: [batch, max_num_blocks] int32 padded block table.
            context_lens: [batch] int32 total sequence lengths including the current step's tokens.

        Returns:
            logits of shape [batch, step_len, vocab_size].
        """
        ...


@dataclass
class SpeculativeGenerationResult:
    """Outputs and telemetry from a speculative or baseline generation run."""

    output_ids: torch.Tensor
    generated_ids: torch.Tensor
    num_rounds: int
    total_draft_proposed: int
    total_draft_accepted: int
    elapsed_s: float
    draft_elapsed_s: float = 0.0
    draft_forward_calls: int = 0

    @property
    def num_generated(self) -> int:
        return int(self.generated_ids.numel())

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_proposed == 0:
            return 0.0
        return float(self.total_draft_accepted) / float(self.total_draft_proposed)

    @property
    def tokens_per_sec(self) -> float:
        if self.elapsed_s <= 0.0:
            return 0.0
        return float(self.num_generated) / self.elapsed_s

    @property
    def tpot_ms(self) -> float:
        if self.num_generated == 0:
            return 0.0
        return (self.elapsed_s * 1000.0) / float(self.num_generated)

    @property
    def avg_draft_step_ms(self) -> float:
        if self.draft_forward_calls == 0:
            return 0.0
        return (self.draft_elapsed_s * 1000.0) / float(self.draft_forward_calls)


class SpeculativeEngine:
    """Dual-model speculative decoding engine with atomic C++20 KV-cache rollback."""

    def __init__(
        self,
        target_model: PagedCausalLM,
        draft_model: PagedCausalLM,
        target_num_blocks: int = 512,
        draft_num_blocks: int = 512,
        block_size: int = 16,
        target_kv_cache: Int8KVCachePool | None = None,
        draft_kv_cache: Int8KVCachePool | None = None,
        use_cuda_graph_draft: bool = False,
        cuda_graph_batch_sizes: Sequence[int] = (1,),
    ) -> None:
        if not _devices_equal(target_model.device, draft_model.device):
            raise ValueError(
                f"Target device {target_model.device} != draft device {draft_model.device}"
            )
        vocab_size = min(int(target_model.vocab_size), int(draft_model.vocab_size))
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        self.target_model = target_model
        self.draft_model = draft_model
        self.vocab_size = vocab_size
        self.device = target_model.device
        self.block_size = int(block_size)

        if target_kv_cache is not None:
            self.target_kv_cache = target_kv_cache
        else:
            self.target_kv_cache = Int8KVCachePool(
                num_layers=target_model.num_layers,
                num_blocks=target_num_blocks,
                num_kv_heads=target_model.num_kv_heads,
                block_size=self.block_size,
                head_dim=target_model.head_dim,
                device=self.device,
            )

        if draft_kv_cache is not None:
            self.draft_kv_cache = draft_kv_cache
        else:
            self.draft_kv_cache = Int8KVCachePool(
                num_layers=draft_model.num_layers,
                num_blocks=draft_num_blocks,
                num_kv_heads=draft_model.num_kv_heads,
                block_size=self.block_size,
                head_dim=draft_model.head_dim,
                device=self.device,
            )

        self.target_kv_manager: PagedBlockManager = self.target_kv_cache.block_manager
        self.draft_kv_manager: PagedBlockManager = self.draft_kv_cache.block_manager

        if self.target_kv_manager.block_size() != self.draft_kv_manager.block_size():
            raise ValueError("target_kv_cache and draft_kv_cache must share the same block_size")
        self.block_size = self.target_kv_manager.block_size()
        self.use_cuda_graph_draft = bool(use_cuda_graph_draft)
        if self.use_cuda_graph_draft:
            from spec_kv.models.cuda_graph_runner import CUDAGraphDraftRunner

            self.draft_model = CUDAGraphDraftRunner(
                self.draft_model,
                self.draft_kv_cache,
                batch_sizes=cuda_graph_batch_sizes,
            )
            self.draft_model.capture()
        self._next_seq_id = 1

    def allocate_seq_id(self) -> int:
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        return seq_id

    def free_sequence(self, seq_id: int) -> None:
        self.target_kv_manager.free_sequence(seq_id)
        self.draft_kv_manager.free_sequence(seq_id)

    def assert_invariants(self, seq_id: int | None = None) -> None:
        if not self.target_kv_manager.verify_invariants():
            raise AssertionError("target_kv_manager failed verify_invariants()")
        if not self.draft_kv_manager.verify_invariants():
            raise AssertionError("draft_kv_manager failed verify_invariants()")
        if seq_id is not None:
            t_has = self.target_kv_manager.has_sequence(seq_id)
            d_has = self.draft_kv_manager.has_sequence(seq_id)
            if t_has != d_has:
                raise AssertionError(f"Sequence {seq_id} presence mismatch: target={t_has}, draft={d_has}")
            if t_has:
                t_len = self.target_kv_manager.get_committed_len(seq_id)
                d_len = self.draft_kv_manager.get_committed_len(seq_id)
                if t_len != d_len:
                    raise AssertionError(
                        f"Committed length mismatch for seq {seq_id}: target={t_len}, draft={d_len}"
                    )

    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probs = logits_to_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        tok = torch.multinomial(probs, num_samples=1, generator=generator)
        return tok, probs

    def _run_model_step(
        self,
        model: PagedCausalLM,
        kv_cache: Int8KVCachePool,
        seq_id: int,
        input_ids: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        step_len = int(input_ids.shape[1])
        slot_mapping = kv_cache.compute_slot_mapping(seq_id, start_pos, step_len, device=self.device)
        block_tables = kv_cache.build_block_table_tensor([seq_id], device=self.device)
        context_lens = torch.tensor([start_pos + step_len], dtype=torch.int32, device=self.device)
        position_ids = torch.arange(
            start_pos, start_pos + step_len, dtype=torch.int64, device=self.device
        ).unsqueeze(0)
        logits = model.forward_step(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )
        return logits[..., : self.vocab_size]

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        lookahead_k: int = 5,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        seq_id: int | None = None,
        generator: torch.Generator | None = None,
        free_on_finish: bool = True,
    ) -> SpeculativeGenerationResult:
        """Run end-to-end speculative decoding (or target-only baseline when lookahead_k == 0)."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if lookahead_k < 0:
            raise ValueError(f"lookahead_k must be non-negative, got {lookahead_k}")

        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"Expected prompt_ids of shape [1, prompt_len], got {prompt_ids.shape}")
        prompt_ids = prompt_ids.to(device=self.device, dtype=torch.int64)
        prompt_len = int(prompt_ids.shape[1])
        if prompt_len == 0:
            raise ValueError("prompt_ids must contain at least 1 token")
        if generator is not None and not _devices_equal(generator.device, self.device):
            raise ValueError(f"generator device {generator.device} != engine device {self.device}")

        if seq_id is None:
            seq_id = self.allocate_seq_id()

        if max_new_tokens == 0:
            return SpeculativeGenerationResult(
                output_ids=prompt_ids.clone(),
                generated_ids=torch.empty((1, 0), dtype=torch.int64, device=self.device),
                num_rounds=0,
                total_draft_proposed=0,
                total_draft_accepted=0,
                elapsed_s=0.0,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        generated_list: list[int] = []
        num_rounds = 0
        total_draft_proposed = 0
        total_draft_accepted = 0
        draft_forward_calls = 0
        draft_cpu_elapsed_s = 0.0
        draft_cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        try:
            # --- Prefill ---
            if not self.target_kv_manager.reserve_speculative(seq_id, prompt_len):
                raise MemoryError(
                    f"Insufficient target KV blocks for prompt_len={prompt_len} "
                    f"(free={self.target_kv_manager.num_free_blocks()})"
                )
            if lookahead_k > 0 and not self.draft_kv_manager.reserve_speculative(seq_id, prompt_len):
                self.target_kv_manager.free_sequence(seq_id)
                raise MemoryError(
                    f"Insufficient draft KV blocks for prompt_len={prompt_len} "
                    f"(free={self.draft_kv_manager.num_free_blocks()})"
                )

            target_prefill_logits = self._run_model_step(
                self.target_model, self.target_kv_cache, seq_id, prompt_ids, start_pos=0
            )
            self.target_kv_manager.commit_and_rollback(seq_id, prompt_len)

            if lookahead_k > 0:
                self._run_model_step(
                    self.draft_model, self.draft_kv_cache, seq_id, prompt_ids, start_pos=0
                )
                self.draft_kv_manager.commit_and_rollback(seq_id, prompt_len)
                self.assert_invariants(seq_id)
            else:
                assert self.target_kv_manager.verify_invariants()

            first_tok, _ = self._sample_from_logits(
                target_prefill_logits[:, -1, :], temperature, top_k, top_p, generator
            )
            first_id = int(first_tok.item())
            generated_list.append(first_id)
            next_token = first_tok.view(1, 1)

            if (eos_token_id is not None and first_id == eos_token_id) or len(generated_list) >= max_new_tokens:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed = time.perf_counter() - t_start
                gen_t = torch.tensor([generated_list], dtype=torch.int64, device=self.device)
                return SpeculativeGenerationResult(
                    output_ids=torch.cat([prompt_ids, gen_t], dim=1),
                    generated_ids=gen_t,
                    num_rounds=0,
                    total_draft_proposed=0,
                    total_draft_accepted=0,
                    elapsed_s=elapsed,
                )

            # --- Decode Loop ---
            while len(generated_list) < max_new_tokens:
                remaining = max_new_tokens - len(generated_list)
                if lookahead_k == 0 or remaining == 1:
                    start_pos = self.target_kv_manager.get_committed_len(seq_id)
                    if not self.target_kv_manager.reserve_speculative(seq_id, 1):
                        raise MemoryError("Target KV cache OOM during single-token decode")
                    logits = self._run_model_step(
                        self.target_model, self.target_kv_cache, seq_id, next_token, start_pos=start_pos
                    )
                    self.target_kv_manager.commit_and_rollback(seq_id, 1)

                    if lookahead_k > 0:
                        if not self.draft_kv_manager.reserve_speculative(seq_id, 1):
                            raise MemoryError("Draft KV cache OOM during sync step")
                        self._run_model_step(
                            self.draft_model, self.draft_kv_cache, seq_id, next_token, start_pos=start_pos
                        )
                        self.draft_kv_manager.commit_and_rollback(seq_id, 1)
                        self.assert_invariants(seq_id)
                    else:
                        assert self.target_kv_manager.verify_invariants()

                    tok, _ = self._sample_from_logits(
                        logits[:, -1, :], temperature, top_k, top_p, generator
                    )
                    tok_id = int(tok.item())
                    generated_list.append(tok_id)
                    next_token = tok.view(1, 1)
                    num_rounds += 1
                    if eos_token_id is not None and tok_id == eos_token_id:
                        break
                    continue

                k_round = min(lookahead_k, remaining)
                start_pos = self.target_kv_manager.get_committed_len(seq_id)

                # Step 1: Draft model generates K tokens, reserving K slots in draft_kv_manager
                if not self.draft_kv_manager.reserve_speculative(seq_id, k_round):
                    raise MemoryError(
                        f"Insufficient draft KV blocks at pos={start_pos} for k={k_round}"
                    )

                draft_tokens: list[torch.Tensor] = []
                draft_probs_list: list[torch.Tensor] = []
                cur_tok = next_token
                for step_idx in range(k_round):
                    if self.device.type == "cuda":
                        ev_start = torch.cuda.Event(enable_timing=True)
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_start.record()
                        d_logits = self._run_model_step(
                            self.draft_model,
                            self.draft_kv_cache,
                            seq_id,
                            cur_tok,
                            start_pos=start_pos + step_idx,
                        )
                        ev_end.record()
                        draft_cuda_events.append((ev_start, ev_end))
                    else:
                        t_d0 = time.perf_counter()
                        d_logits = self._run_model_step(
                            self.draft_model,
                            self.draft_kv_cache,
                            seq_id,
                            cur_tok,
                            start_pos=start_pos + step_idx,
                        )
                        draft_cpu_elapsed_s += time.perf_counter() - t_d0
                    draft_forward_calls += 1
                    d_tok, d_prob = self._sample_from_logits(
                        d_logits[:, -1, :], temperature, top_k, top_p, generator
                    )
                    draft_tokens.append(d_tok.view(1, 1))
                    draft_probs_list.append(d_prob)
                    cur_tok = d_tok.view(1, 1)

                draft_token_ids = torch.cat(draft_tokens, dim=1)  # [1, k_round]
                draft_probs = torch.stack(draft_probs_list, dim=1)  # [1, k_round, V]

                # Step 2: Target runs ONE parallel forward pass on [next_token, d_0, ..., d_{K-1}] (K + 1 slots)
                if not self.target_kv_manager.reserve_speculative(seq_id, k_round + 1):
                    self.draft_kv_manager.commit_and_rollback(seq_id, 0)
                    raise MemoryError(
                        f"Insufficient target KV blocks at pos={start_pos} for k+1={k_round + 1}"
                    )

                candidate_ids = torch.cat([next_token, draft_token_ids], dim=1)  # [1, k_round + 1]
                target_logits = self._run_model_step(
                    self.target_model,
                    self.target_kv_cache,
                    seq_id,
                    candidate_ids,
                    start_pos=start_pos,
                )
                target_probs = logits_to_probs(
                    target_logits, temperature=temperature, top_k=top_k, top_p=top_p
                )  # [1, k_round + 1, V]

                # Step 3: Exact lossless verification
                verify_res = speculative_verify(
                    draft_token_ids=draft_token_ids,
                    draft_probs=draft_probs,
                    target_probs=target_probs,
                    generator=generator,
                )
                num_accepted = int(verify_res.num_draft_accepted[0].item())
                emitted_tokens = verify_res.accepted_tokens[0]  # [num_accepted + 1]

                total_draft_proposed += k_round
                total_draft_accepted += num_accepted
                num_rounds += 1

                # Step 4: Atomic commit and KV rollback on both managers
                # next_token (at start_pos) + num_accepted draft tokens -> num_accepted + 1 committed KV slots.
                target_commit_count = num_accepted + 1
                self.target_kv_manager.commit_and_rollback(seq_id, target_commit_count)

                if num_accepted < k_round:
                    self.draft_kv_manager.commit_and_rollback(seq_id, num_accepted + 1)
                else:
                    # All K draft tokens were accepted; draft KV already has [next_token, d_0..d_{K-2}].
                    # Commit those K slots, then materialize d_{K-1} into draft KV so both managers stay aligned.
                    self.draft_kv_manager.commit_and_rollback(seq_id, k_round)
                    sync_pos = start_pos + k_round
                    if not self.draft_kv_manager.reserve_speculative(seq_id, 1):
                        raise MemoryError(
                            f"Insufficient draft KV blocks to materialize final accepted draft token at pos={sync_pos}"
                        )
                    self._run_model_step(
                        self.draft_model,
                        self.draft_kv_cache,
                        seq_id,
                        draft_token_ids[:, -1:],
                        start_pos=sync_pos,
                    )
                    self.draft_kv_manager.commit_and_rollback(seq_id, 1)

                # Step 5: Verify C++20 block-manager invariants after every round
                self.assert_invariants(seq_id)

                emitted_ids = emitted_tokens.tolist()
                hit_eos = False
                for tok_id in emitted_ids:
                    generated_list.append(int(tok_id))
                    if eos_token_id is not None and int(tok_id) == eos_token_id:
                        hit_eos = True
                        break
                    if len(generated_list) >= max_new_tokens:
                        break

                next_token = emitted_tokens[-1:].view(1, 1)
                if hit_eos:
                    break

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                draft_elapsed_s = sum(e0.elapsed_time(e1) for e0, e1 in draft_cuda_events) / 1000.0
            else:
                draft_elapsed_s = draft_cpu_elapsed_s
            elapsed = time.perf_counter() - t_start
            gen_t = torch.tensor([generated_list], dtype=torch.int64, device=self.device)
            return SpeculativeGenerationResult(
                output_ids=torch.cat([prompt_ids, gen_t], dim=1),
                generated_ids=gen_t,
                num_rounds=num_rounds,
                total_draft_proposed=total_draft_proposed,
                total_draft_accepted=total_draft_accepted,
                elapsed_s=elapsed,
                draft_elapsed_s=draft_elapsed_s,
                draft_forward_calls=draft_forward_calls,
            )
        finally:
            if free_on_finish:
                self.free_sequence(seq_id)
                self.assert_invariants()
