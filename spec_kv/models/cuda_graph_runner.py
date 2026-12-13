from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from spec_kv.kv_cache import Int8KVCachePool

if TYPE_CHECKING:
    from spec_kv.speculative.engine import PagedCausalLM


@dataclass
class _CapturedGraphState:
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    logits_out: torch.Tensor


class CUDAGraphDraftRunner:
    """CUDA Graph capture and replay wrapper for fixed-shape (q_len == 1) draft decoding."""

    def __init__(
        self,
        model: PagedCausalLM,
        kv_cache: Int8KVCachePool,
        batch_sizes: Sequence[int] = (1,),
        max_num_blocks: int | None = None,
        warmup_steps: int = 3,
    ) -> None:
        if not batch_sizes:
            raise ValueError("batch_sizes must contain at least one positive batch size")
        clean_batches = tuple(sorted({int(b) for b in batch_sizes}))
        if any(b <= 0 for b in clean_batches):
            raise ValueError(f"All batch_sizes must be positive, got {clean_batches}")
        if warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}")

        if max_num_blocks is None:
            resolved_max_blocks = min(kv_cache.num_blocks, 256) if kv_cache.num_blocks > 0 else 1
        else:
            resolved_max_blocks = int(max_num_blocks)
        if resolved_max_blocks <= 0:
            raise ValueError(f"max_num_blocks must be positive, got {resolved_max_blocks}")

        self.model = model
        self.kv_cache = kv_cache
        self.batch_sizes = clean_batches
        self.max_num_blocks = resolved_max_blocks
        self.warmup_steps = int(warmup_steps)

        # Expose PagedCausalLM protocol attributes cleanly
        self.device = model.device
        self.vocab_size = int(model.vocab_size)
        self.num_layers = int(model.num_layers)
        self.num_kv_heads = int(model.num_kv_heads)
        self.head_dim = int(model.head_dim)

        self._graphs: dict[int, _CapturedGraphState] = {}

    def is_captured(self, batch_size: int | None = None) -> bool:
        if batch_size is not None:
            return int(batch_size) in self._graphs
        return len(self._graphs) > 0

    @torch.inference_mode()
    def capture(self) -> None:
        """Warmup and capture CUDA graphs for all configured decode batch sizes on CUDA."""
        if not torch.cuda.is_available() or self.device.type != "cuda":
            # CPU fallback mode: remain uncaptured and delegate transparently to eager forward_step.
            return

        if self.kv_cache.num_blocks <= 0:
            raise ValueError("Cannot capture CUDA graphs with an empty KV cache pool (num_blocks=0)")

        decode_fn = getattr(self.model, "forward_decode_graph_body", self.model.forward_step)

        # Preserve block 0 of the KV pool so warmup/capture leaves zero side effects on cache state
        saved_k = self.kv_cache.k_cache[:, 0].clone()
        saved_v = self.kv_cache.v_cache[:, 0].clone()
        saved_ks = self.kv_cache.k_scales[:, 0].clone()
        saved_vs = self.kv_cache.v_scales[:, 0].clone()

        self._graphs.clear()
        capture_stream = torch.cuda.Stream(device=self.device)
        graph_pool = torch.cuda.graph_pool_handle()

        torch.cuda.synchronize(self.device)
        try:
            for bsz in self.batch_sizes:
                static_input_ids = torch.zeros((bsz, 1), dtype=torch.int64, device=self.device)
                static_position_ids = torch.zeros((bsz, 1), dtype=torch.int64, device=self.device)
                static_slot_mapping = torch.zeros((bsz,), dtype=torch.int32, device=self.device)
                static_block_tables = torch.zeros(
                    (bsz, self.max_num_blocks), dtype=torch.int32, device=self.device
                )
                static_context_lens = torch.ones((bsz,), dtype=torch.int32, device=self.device)

                # Warmup on dedicated stream to initialize Triton JIT kernels & cuBLAS workspaces
                logits_out: torch.Tensor | None = None
                with torch.cuda.stream(capture_stream):
                    for _ in range(self.warmup_steps):
                        warm_logits = decode_fn(
                            static_input_ids,
                            static_position_ids,
                            self.kv_cache,
                            static_slot_mapping,
                            static_block_tables,
                            static_context_lens,
                        )
                    assert warm_logits is not None
                    logits_out = torch.empty_like(warm_logits)
                capture_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=graph_pool, stream=capture_stream):
                    captured_logits = decode_fn(
                        static_input_ids,
                        static_position_ids,
                        self.kv_cache,
                        static_slot_mapping,
                        static_block_tables,
                        static_context_lens,
                    )
                    logits_out.copy_(captured_logits)

                self._graphs[bsz] = _CapturedGraphState(
                    graph=graph,
                    input_ids=static_input_ids,
                    position_ids=static_position_ids,
                    slot_mapping=static_slot_mapping,
                    block_tables=static_block_tables,
                    context_lens=static_context_lens,
                    logits_out=logits_out,
                )
            torch.cuda.synchronize(self.device)
        finally:
            self.kv_cache.k_cache[:, 0].copy_(saved_k)
            self.kv_cache.v_cache[:, 0].copy_(saved_v)
            self.kv_cache.k_scales[:, 0].copy_(saved_ks)
            self.kv_cache.v_scales[:, 0].copy_(saved_vs)
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Int8KVCachePool,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Replay captured CUDA graph for matching q_len == 1 decode shapes, else run eager."""
        batch_size, q_len = input_ids.shape
        if (
            q_len == 1
            and kv_cache is self.kv_cache
            and batch_size in self._graphs
            and block_tables.shape[1] <= self.max_num_blocks
        ):
            state = self._graphs[batch_size]
            state.input_ids.copy_(input_ids, non_blocking=True)
            state.position_ids.copy_(position_ids, non_blocking=True)
            state.slot_mapping.copy_(slot_mapping, non_blocking=True)

            cur_cols = int(block_tables.shape[1])
            if cur_cols > 0:
                state.block_tables[:, :cur_cols].copy_(block_tables, non_blocking=True)
            if cur_cols < self.max_num_blocks:
                state.block_tables[:, cur_cols:].zero_()

            state.context_lens.copy_(context_lens, non_blocking=True)
            state.graph.replay()
            return state.logits_out.clone()

        return self.model.forward_step(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )
