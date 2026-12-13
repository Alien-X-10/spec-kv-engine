from __future__ import annotations

from typing import Sequence

import torch

from _spec_kv_cpp import PagedBlockManager


def pack_block_tables(
    block_tables: Sequence[Sequence[int]],
    device: torch.device | str | None = None,
    pad_value: int = 0,
) -> torch.Tensor:
    """Pack variable-length Python block tables into a padded [batch, max_num_blocks] int32 tensor."""
    batch_size = len(block_tables)
    if batch_size == 0:
        return torch.empty((0, 0), dtype=torch.int32, device=device)

    max_num_blocks = max((len(bt) for bt in block_tables), default=0)
    if max_num_blocks == 0:
        return torch.empty((batch_size, 0), dtype=torch.int32, device=device)

    packed = torch.full(
        (batch_size, max_num_blocks),
        fill_value=pad_value,
        dtype=torch.int32,
        device="cpu",
    )
    for row_idx, bt in enumerate(block_tables):
        if bt:
            packed[row_idx, : len(bt)] = torch.tensor(bt, dtype=torch.int32)

    if device is not None and packed.device != torch.device(device):
        return packed.to(device=device)
    return packed


class PagedKVCache:
    """Pre-allocated per-layer INT8 KV-cache pool with FP16 per-token per-head scales."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        device: torch.device | str = "cuda",
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")

        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)

        self.block_manager = PagedBlockManager(self.num_blocks, self.block_size)

        kv_shape = (self.num_layers, self.num_blocks, self.num_kv_heads, self.block_size, self.head_dim)
        scale_shape = (self.num_layers, self.num_blocks, self.num_kv_heads, self.block_size)

        self.k_cache = torch.zeros(kv_shape, dtype=torch.int8, device=self.device)
        self.v_cache = torch.zeros(kv_shape, dtype=torch.int8, device=self.device)
        self.k_scales = torch.ones(scale_shape, dtype=torch.float16, device=self.device)
        self.v_scales = torch.ones(scale_shape, dtype=torch.float16, device=self.device)

    def layer_tensors(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (k_cache, v_cache, k_scales, v_scales) views for a single transformer layer."""
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of bounds for {self.num_layers} layers")
        return (
            self.k_cache[layer_idx],
            self.v_cache[layer_idx],
            self.k_scales[layer_idx],
            self.v_scales[layer_idx],
        )

    def build_block_table_tensor(
        self,
        seq_ids: Sequence[int],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Pack block tables for seq_ids into a padded [batch, max_num_blocks] int32 tensor."""
        target_device = self.device if device is None else torch.device(device)
        block_tables = [self.block_manager.get_block_table(seq_id) for seq_id in seq_ids]
        return pack_block_tables(block_tables, device=target_device, pad_value=0)

    def build_context_lens_tensor(
        self,
        seq_ids: Sequence[int],
        device: torch.device | str | None = None,
        use_speculative: bool = False,
    ) -> torch.Tensor:
        """Build [batch] int32 context length tensor from committed or speculative sequence lengths."""
        target_device = self.device if device is None else torch.device(device)
        if use_speculative:
            lens = [self.block_manager.get_speculative_len(seq_id) for seq_id in seq_ids]
        else:
            lens = [self.block_manager.get_committed_len(seq_id) for seq_id in seq_ids]
        return torch.tensor(lens, dtype=torch.int32, device=target_device)

    def compute_slot_mapping(
        self,
        seq_id: int,
        start_pos: int,
        num_tokens: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Map logical token positions [start_pos, start_pos + num_tokens) to flat KV slot indices."""
        if start_pos < 0 or num_tokens < 0:
            raise ValueError("start_pos and num_tokens must be non-negative")
        target_device = self.device if device is None else torch.device(device)
        if num_tokens == 0:
            return torch.empty((0,), dtype=torch.int32, device=target_device)

        block_table = self.block_manager.get_block_table(seq_id)
        end_pos = start_pos + num_tokens
        max_capacity = len(block_table) * self.block_size
        if end_pos > max_capacity:
            raise ValueError(
                f"Token range [{start_pos}, {end_pos}) exceeds allocated capacity {max_capacity} "
                f"for sequence {seq_id}"
            )

        slots = [
            block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(start_pos, end_pos)
        ]
        return torch.tensor(slots, dtype=torch.int32, device=target_device)

    def memory_footprint_bytes(self) -> int:
        """Return exact byte footprint of the pre-allocated KV cache and scale tensors."""
        return (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
            + self.k_scales.numel() * self.k_scales.element_size()
            + self.v_scales.numel() * self.v_scales.element_size()
        )

    def memory_footprint_mb(self) -> float:
        return self.memory_footprint_bytes() / (1024.0 * 1024.0)


Int8KVCachePool = PagedKVCache

