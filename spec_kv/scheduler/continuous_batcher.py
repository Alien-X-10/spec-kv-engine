from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import torch

from _spec_kv_cpp import PagedBlockManager
from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.speculative.engine import PagedCausalLM
from spec_kv.speculative.rejection_sampler import _devices_equal, logits_to_probs


class RequestStatus(str, Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    PREEMPTED = "PREEMPTED"
    FINISHED = "FINISHED"


@dataclass
class RequestState:
    """Lifecycle and telemetry state for a single continuous-batching request."""

    seq_id: int
    prompt_ids: list[int]
    generated_ids: list[int] = field(default_factory=list)
    max_new_tokens: int = 128
    status: RequestStatus = RequestStatus.WAITING
    arrival_step: int = 0
    first_token_step: int | None = None
    finish_step: int | None = None
    eos_token_id: int | None = None

    arrival_time_s: float = 0.0
    first_token_time_s: float | None = None
    finish_time_s: float | None = None
    _next_token: int | None = field(default=None, repr=False)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.generated_ids)

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_time_s is None:
            return None
        return max(0.0, (self.first_token_time_s - self.arrival_time_s) * 1000.0)

    @property
    def e2e_latency_ms(self) -> float | None:
        if self.finish_time_s is None:
            return None
        return max(0.0, (self.finish_time_s - self.arrival_time_s) * 1000.0)

    @property
    def tpot_ms(self) -> float | None:
        if self.finish_time_s is None or self.first_token_time_s is None:
            return None
        if len(self.generated_ids) <= 1:
            return 0.0
        return max(
            0.0,
            (self.finish_time_s - self.first_token_time_s)
            * 1000.0
            / float(len(self.generated_ids) - 1),
        )


@dataclass
class SchedulerMetrics:
    """Aggregate continuous-batching performance and resource telemetry."""

    total_steps: int
    total_requests: int
    completed_requests: int
    total_generated_tokens: int
    total_elapsed_s: float
    throughput_tok_s: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    mean_tpot_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    mean_e2e_ms: float
    p50_e2e_ms: float
    p95_e2e_ms: float
    peak_batch_size: int
    num_preemptions: int
    total_decode_slots: int
    wasted_decode_slots: int
    per_request: list[dict[str, Any]]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * float(len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _ceil_div(a: int, b: int) -> int:
    return 0 if a <= 0 else (a + b - 1) // b


class ContinuousBatchScheduler:
    """Iteration-level continuous batching scheduler backed by Int8KVCachePool and PagedBlockManager."""

    def __init__(
        self,
        model: PagedCausalLM,
        kv_cache: Int8KVCachePool | None = None,
        num_blocks: int = 512,
        block_size: int = 16,
        max_batch_size: int = 32,
        reserve_blocks: int = 2,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        if reserve_blocks < 0:
            raise ValueError(f"reserve_blocks must be non-negative, got {reserve_blocks}")

        self.model = model
        self.device = model.device
        if generator is not None and not _devices_equal(generator.device, self.device):
            raise ValueError(f"generator device {generator.device} != model device {self.device}")
        self.generator = generator

        if kv_cache is not None:
            self.kv_cache = kv_cache
        else:
            self.kv_cache = Int8KVCachePool(
                num_layers=model.num_layers,
                num_blocks=num_blocks,
                num_kv_heads=model.num_kv_heads,
                block_size=block_size,
                head_dim=model.head_dim,
                device=self.device,
            )

        self.kv_manager: PagedBlockManager = self.kv_cache.block_manager
        self.block_size = self.kv_manager.block_size()
        self.max_batch_size = int(max_batch_size)
        self.reserve_blocks = int(reserve_blocks)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)

        self.waiting_queue: deque[RequestState] = deque()
        self.running: list[RequestState] = []
        self.finished: list[RequestState] = []
        self.all_requests: list[RequestState] = []

        self._next_seq_id = 1
        self.step_count = 0
        self.peak_batch_size = 0
        self.num_preemptions = 0
        self.total_decode_slots = 0
        self.wasted_decode_slots = 0
        self._first_step_time_s: float | None = None
        self._last_step_time_s: float | None = None

    def add_request(
        self,
        prompt_ids: Sequence[int] | torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
        seq_id: int | None = None,
    ) -> RequestState:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if isinstance(prompt_ids, torch.Tensor):
            prompt_list = [int(t) for t in prompt_ids.view(-1).tolist()]
        else:
            prompt_list = [int(t) for t in prompt_ids]
        if not prompt_list:
            raise ValueError("prompt_ids must contain at least 1 token")

        if seq_id is None:
            seq_id = self._next_seq_id
            self._next_seq_id += 1
        else:
            self._next_seq_id = max(self._next_seq_id, int(seq_id) + 1)

        now = time.perf_counter()
        req = RequestState(
            seq_id=int(seq_id),
            prompt_ids=prompt_list,
            max_new_tokens=int(max_new_tokens),
            status=RequestStatus.WAITING,
            arrival_step=self.step_count,
            eos_token_id=eos_token_id,
            arrival_time_s=now,
        )
        self.all_requests.append(req)
        if max_new_tokens == 0:
            req.status = RequestStatus.FINISHED
            req.finish_step = self.step_count
            req.finish_time_s = now
            self.finished.append(req)
        else:
            self.waiting_queue.append(req)
        return req

    def has_pending(self) -> bool:
        return bool(self.waiting_queue or self.running)

    def _sample_tokens(self, logits: torch.Tensor) -> list[int]:
        probs = logits_to_probs(
            logits,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        toks = torch.multinomial(probs, num_samples=1, generator=self.generator).squeeze(-1)
        return [int(x) for x in toks.tolist()]

    def _finish_request(self, req: RequestState, step_num: int, now_s: float) -> None:
        req.status = RequestStatus.FINISHED
        req.finish_step = step_num
        req.finish_time_s = now_s
        req._next_token = None
        if req in self.running:
            self.running.remove(req)
        self.kv_manager.free_sequence(req.seq_id)
        self.finished.append(req)

    def _can_admit(self, req: RequestState) -> bool:
        if len(self.running) >= self.max_batch_size:
            return False
        prefill_len = req.prompt_len + req.num_generated
        req_blocks = _ceil_div(prefill_len, self.block_size)
        free_blocks = self.kv_manager.num_free_blocks()
        if req_blocks > self.kv_manager.total_blocks():
            raise MemoryError(
                f"Request {req.seq_id} needs {req_blocks} blocks for prefill, "
                f"exceeding pool capacity {self.kv_manager.total_blocks()}"
            )
        if len(self.running) == 0:
            return free_blocks >= req_blocks
        return free_blocks >= (req_blocks + self.reserve_blocks)

    @torch.inference_mode()
    def step(self) -> list[RequestState]:
        """Execute one iteration-level decode + admission/prefill step."""
        if not self.has_pending():
            return []

        if self._first_step_time_s is None:
            self._first_step_time_s = time.perf_counter()

        self.step_count += 1
        step_num = self.step_count
        newly_finished: list[RequestState] = []
        preempted_this_step = False

        # --- Phase 1: Batched Decode for active RUNNING sequences ---
        if self.running:
            decode_batch = list(self.running)
            while decode_batch:
                reserved_in_batch: list[RequestState] = []
                oom = False
                for req in decode_batch:
                    if self.kv_manager.reserve_speculative(req.seq_id, 1):
                        reserved_in_batch.append(req)
                    else:
                        oom = True
                        break
                if not oom:
                    break

                # Roll back partial 1-token reservations before preempting
                for req in reserved_in_batch:
                    self.kv_manager.commit_and_rollback(req.seq_id, 0)

                if len(decode_batch) == 1:
                    only_req = decode_batch.pop()
                    self.running.remove(only_req)
                    self.kv_manager.free_sequence(only_req.seq_id)
                    raise MemoryError(
                        f"Sequence {only_req.seq_id} exceeded KV pool capacity "
                        f"({self.kv_manager.total_blocks()} blocks) at len={only_req.total_len}"
                    )

                # Preempt newest / lowest-priority RUNNING sequence
                victim = decode_batch.pop()
                self.running.remove(victim)
                self.kv_manager.free_sequence(victim.seq_id)
                victim.status = RequestStatus.PREEMPTED
                victim._next_token = None
                self.waiting_queue.appendleft(victim)
                self.num_preemptions += 1
                preempted_this_step = True

            if decode_batch:
                input_ids_list: list[list[int]] = []
                pos_list: list[list[int]] = []
                slots_list: list[int] = []

                for req in decode_batch:
                    assert req._next_token is not None
                    cur_pos = self.kv_manager.get_committed_len(req.seq_id)
                    bt = self.kv_manager.get_block_table(req.seq_id)
                    slot = bt[cur_pos // self.block_size] * self.block_size + (cur_pos % self.block_size)
                    input_ids_list.append([req._next_token])
                    pos_list.append([cur_pos])
                    slots_list.append(slot)

                input_ids_t = torch.tensor(input_ids_list, dtype=torch.int64, device=self.device)
                pos_ids_t = torch.tensor(pos_list, dtype=torch.int64, device=self.device)
                slot_mapping_t = torch.tensor(slots_list, dtype=torch.int32, device=self.device)
                seq_ids = [r.seq_id for r in decode_batch]
                block_tables_t = self.kv_cache.build_block_table_tensor(seq_ids, device=self.device)
                context_lens_t = self.kv_cache.build_context_lens_tensor(
                    seq_ids, device=self.device, use_speculative=True
                )

                logits = self.model.forward_step(
                    input_ids=input_ids_t,
                    position_ids=pos_ids_t,
                    kv_cache=self.kv_cache,
                    slot_mapping=slot_mapping_t,
                    block_tables=block_tables_t,
                    context_lens=context_lens_t,
                )

                for req in decode_batch:
                    self.kv_manager.commit_and_rollback(req.seq_id, 1)

                next_tokens = self._sample_tokens(logits[:, -1, :])
                now_s = time.perf_counter()

                self.peak_batch_size = max(self.peak_batch_size, len(decode_batch))
                self.total_decode_slots += len(decode_batch)

                for req, tok_id in zip(decode_batch, next_tokens):
                    req.generated_ids.append(tok_id)
                    if req.first_token_step is None:
                        req.first_token_step = step_num
                        req.first_token_time_s = now_s

                    hit_eos = req.eos_token_id is not None and tok_id == req.eos_token_id
                    if hit_eos or len(req.generated_ids) >= req.max_new_tokens:
                        self._finish_request(req, step_num, now_s)
                        newly_finished.append(req)
                    else:
                        req._next_token = tok_id

        # --- Phase 2: Dynamic Admission & Prefill (backfill slots freed in Phase 1 or prior step) ---
        if not preempted_this_step:
            while self.waiting_queue and self._can_admit(self.waiting_queue[0]):
                req = self.waiting_queue.popleft()
                prefill_tokens = req.prompt_ids + req.generated_ids
                p_len = len(prefill_tokens)

                if not self.kv_manager.reserve_speculative(req.seq_id, p_len):
                    # Put back cleanly if admission condition changed unexpectedly
                    self.waiting_queue.appendleft(req)
                    break

                input_ids_t = torch.tensor([prefill_tokens], dtype=torch.int64, device=self.device)
                pos_ids_t = torch.arange(0, p_len, dtype=torch.int64, device=self.device).unsqueeze(0)
                slot_mapping_t = self.kv_cache.compute_slot_mapping(
                    req.seq_id, 0, p_len, device=self.device
                )
                block_tables_t = self.kv_cache.build_block_table_tensor([req.seq_id], device=self.device)
                context_lens_t = torch.tensor([p_len], dtype=torch.int32, device=self.device)

                logits = self.model.forward_step(
                    input_ids=input_ids_t,
                    position_ids=pos_ids_t,
                    kv_cache=self.kv_cache,
                    slot_mapping=slot_mapping_t,
                    block_tables=block_tables_t,
                    context_lens=context_lens_t,
                )
                self.kv_manager.commit_and_rollback(req.seq_id, p_len)

                tok_id = self._sample_tokens(logits[:, -1, :])[0]
                now_s = time.perf_counter()
                req.generated_ids.append(tok_id)
                if req.first_token_step is None:
                    req.first_token_step = step_num
                    req.first_token_time_s = now_s

                hit_eos = req.eos_token_id is not None and tok_id == req.eos_token_id
                if hit_eos or len(req.generated_ids) >= req.max_new_tokens:
                    self._finish_request(req, step_num, now_s)
                    newly_finished.append(req)
                else:
                    req.status = RequestStatus.RUNNING
                    req._next_token = tok_id
                    self.running.append(req)
                    self.peak_batch_size = max(self.peak_batch_size, len(self.running))

        if not self.kv_manager.verify_invariants():
            raise AssertionError(f"KV manager invariant violated at step {step_num}")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._last_step_time_s = time.perf_counter()
        return newly_finished

    def run_until_complete(self) -> SchedulerMetrics:
        """Drain all queued and running requests and return aggregate telemetry."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_start = time.perf_counter()
        while self.has_pending():
            self.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_end = time.perf_counter()

        if self._first_step_time_s is None:
            self._first_step_time_s = wall_start
        self._last_step_time_s = wall_end
        return self.get_metrics(elapsed_override_s=wall_end - wall_start)

    def get_metrics(self, elapsed_override_s: float | None = None) -> SchedulerMetrics:
        if elapsed_override_s is not None:
            elapsed_s = max(0.0, elapsed_override_s)
        elif self._first_step_time_s is not None and self._last_step_time_s is not None:
            elapsed_s = max(0.0, self._last_step_time_s - self._first_step_time_s)
        else:
            elapsed_s = 0.0

        ttfts: list[float] = []
        tpots: list[float] = []
        e2es: list[float] = []
        per_request: list[dict[str, Any]] = []
        total_generated = 0

        for req in self.finished:
            total_generated += req.num_generated
            ttft = req.ttft_ms
            tpot = req.tpot_ms
            e2e = req.e2e_latency_ms
            if ttft is not None:
                ttfts.append(ttft)
            if tpot is not None and req.num_generated > 1:
                tpots.append(tpot)
            if e2e is not None:
                e2es.append(e2e)
            per_request.append(
                {
                    "seq_id": req.seq_id,
                    "prompt_len": req.prompt_len,
                    "generated_len": req.num_generated,
                    "arrival_step": req.arrival_step,
                    "first_token_step": req.first_token_step,
                    "finish_step": req.finish_step,
                    "ttft_ms": ttft,
                    "tpot_ms": tpot,
                    "e2e_latency_ms": e2e,
                }
            )

        tps = (float(total_generated) / elapsed_s) if elapsed_s > 0.0 else 0.0
        return SchedulerMetrics(
            total_steps=self.step_count,
            total_requests=len(self.all_requests),
            completed_requests=len(self.finished),
            total_generated_tokens=total_generated,
            total_elapsed_s=elapsed_s,
            throughput_tok_s=tps,
            mean_ttft_ms=(sum(ttfts) / len(ttfts)) if ttfts else 0.0,
            p50_ttft_ms=_percentile(ttfts, 50.0),
            p95_ttft_ms=_percentile(ttfts, 95.0),
            mean_tpot_ms=(sum(tpots) / len(tpots)) if tpots else 0.0,
            p50_tpot_ms=_percentile(tpots, 50.0),
            p95_tpot_ms=_percentile(tpots, 95.0),
            mean_e2e_ms=(sum(e2es) / len(e2es)) if e2es else 0.0,
            p50_e2e_ms=_percentile(e2es, 50.0),
            p95_e2e_ms=_percentile(e2es, 95.0),
            peak_batch_size=self.peak_batch_size,
            num_preemptions=self.num_preemptions,
            total_decode_slots=self.total_decode_slots,
            wasted_decode_slots=self.wasted_decode_slots,
            per_request=per_request,
        )
