from __future__ import annotations

import math

import pytest
import torch

from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.models.hf_paged_adapter import _kv_write_int8_cpu_fallback, _paged_causal_attn_int8_cpu_fallback
from spec_kv.speculative.engine import SpeculativeEngine


class MockPagedCausalLM:
    """Deterministic causal LM backed directly by Int8KVCachePool for rollback & parity testing."""

    def __init__(
        self,
        vocab_size: int = 48,
        num_layers: int = 2,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 16,
        seed: int = 100,
        logit_perturbation: float = 0.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        hidden_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        self.embed = (torch.randn((vocab_size, hidden_dim), generator=gen) * 0.6).to(self.device)
        self.pos_embed = (torch.randn((2048, hidden_dim), generator=gen) * 0.15).to(self.device)
        self.q_projs = [
            (torch.randn((hidden_dim, hidden_dim), generator=gen) / math.sqrt(hidden_dim)).to(self.device)
            for _ in range(num_layers)
        ]
        self.k_projs = [
            (torch.randn((hidden_dim, kv_dim), generator=gen) / math.sqrt(hidden_dim)).to(self.device)
            for _ in range(num_layers)
        ]
        self.v_projs = [
            (torch.randn((hidden_dim, kv_dim), generator=gen) / math.sqrt(hidden_dim)).to(self.device)
            for _ in range(num_layers)
        ]
        self.o_projs = [
            (torch.randn((hidden_dim, hidden_dim), generator=gen) / math.sqrt(hidden_dim)).to(self.device)
            for _ in range(num_layers)
        ]
        self.lm_head = (torch.randn((hidden_dim, vocab_size), generator=gen) / math.sqrt(hidden_dim)).to(self.device)
        if logit_perturbation > 0.0:
            self.lm_head = self.lm_head + torch.randn(self.lm_head.shape, generator=gen).to(self.device) * logit_perturbation

    def forward_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Int8KVCachePool,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        batch, step_len = input_ids.shape
        hidden_dim = self.num_q_heads * self.head_dim
        x = self.embed[input_ids] + self.pos_embed[position_ids]  # [B, S, hidden]
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        for layer_idx in range(self.num_layers):
            q = (x @ self.q_projs[layer_idx]).view(batch, step_len, self.num_q_heads, self.head_dim)
            k = (x @ self.k_projs[layer_idx]).view(batch * step_len, self.num_kv_heads, self.head_dim)
            v = (x @ self.v_projs[layer_idx]).view(batch * step_len, self.num_kv_heads, self.head_dim)

            kc, vc, ks, vs = kv_cache.layer_tensors(layer_idx)
            k_fp16 = k.to(torch.float16).contiguous()
            v_fp16 = v.to(torch.float16).contiguous()
            q_fp16 = q.to(torch.float16).contiguous()

            if self.device.type == "cuda":
                from spec_kv.kernels.kv_write_int8 import kv_write_int8
                from spec_kv.kernels.paged_attn_int8 import paged_attention_int8, paged_causal_attention_int8

                kv_write_int8(k_fp16, v_fp16, kc, vc, ks, vs, slot_mapping)
                if step_len == 1:
                    attn = paged_attention_int8(
                        q_fp16.squeeze(1), kc, vc, ks, vs, block_tables, context_lens, sm_scale=sm_scale
                    ).unsqueeze(1)
                else:
                    attn = paged_causal_attention_int8(
                        q_fp16, kc, vc, ks, vs, block_tables, context_lens, sm_scale=sm_scale
                    )
            else:
                _kv_write_int8_cpu_fallback(k_fp16, v_fp16, kc, vc, ks, vs, slot_mapping)
                attn = _paged_causal_attn_int8_cpu_fallback(
                    q_fp16, kc, vc, ks, vs, block_tables, context_lens, sm_scale=sm_scale
                )

            attn_flat = attn.float().reshape(batch, step_len, hidden_dim)
            x = torch.tanh(x + attn_flat @ self.o_projs[layer_idx])

        return x @ self.lm_head


def test_greedy_exact_parity_and_zero_leaks_over_500_steps() -> None:
    """Verify exact token-for-token greedy parity with target baseline and 0 leaked blocks across 550+ tokens."""
    target = MockPagedCausalLM(seed=42, logit_perturbation=0.0, device="cpu")
    # Draft shares target base weights + perturbation so it accepts ~40-70% and rejects frequently
    draft = MockPagedCausalLM(seed=42, logit_perturbation=0.35, device="cpu")

    block_size = 4
    total_blocks = 200  # enough for 560+ tokens at block_size=4
    engine = SpeculativeEngine(
        target_model=target,
        draft_model=draft,
        target_num_blocks=total_blocks,
        draft_num_blocks=total_blocks,
        block_size=block_size,
    )

    prompt = torch.tensor([[1, 5, 12, 7, 23, 3]], dtype=torch.int64)
    max_new_tokens = 560

    baseline = engine.generate(prompt, max_new_tokens=max_new_tokens, lookahead_k=0, temperature=0.0)
    assert engine.target_kv_manager.num_free_blocks() == total_blocks
    assert engine.draft_kv_manager.num_free_blocks() == total_blocks

    spec_res = engine.generate(prompt, max_new_tokens=max_new_tokens, lookahead_k=5, temperature=0.0)
    assert spec_res.num_generated == max_new_tokens
    assert torch.equal(spec_res.output_ids, baseline.output_ids), "Speculative greedy output diverged from baseline!"
    assert 0.0 < spec_res.acceptance_rate < 1.0, (
        f"Expected mixed accept/reject rounds to exercise rollback, got alpha={spec_res.acceptance_rate}"
    )

    # Zero leaked KV blocks after sequence completion
    assert engine.target_kv_manager.num_free_blocks() == total_blocks
    assert engine.target_kv_manager.num_active_blocks() == 0
    assert engine.draft_kv_manager.num_free_blocks() == total_blocks
    assert engine.draft_kv_manager.num_active_blocks() == 0
    engine.assert_invariants()


def test_sampled_rollback_kv_integrity_over_500_rounds() -> None:
    """Run >500 stochastic speculative rounds with small block_size=4 and verify KV contents & zero leaks."""
    target = MockPagedCausalLM(seed=101, logit_perturbation=0.0, device="cpu")
    # Independent draft seed causes heavy rejections & frequent multi-block rollbacks
    draft = MockPagedCausalLM(seed=202, logit_perturbation=0.5, device="cpu")

    block_size = 4
    total_blocks = 300
    engine = SpeculativeEngine(
        target_model=target,
        draft_model=draft,
        target_num_blocks=total_blocks,
        draft_num_blocks=total_blocks,
        block_size=block_size,
    )

    prompt = torch.tensor([[4, 9, 15, 2]], dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(777)

    # Keep seq alive after generate so we can inspect committed KV state before freeing
    seq_id = 11
    res = engine.generate(
        prompt,
        max_new_tokens=760,
        lookahead_k=3,
        temperature=0.8,
        seq_id=seq_id,
        generator=gen,
        free_on_finish=False,
    )
    # With an uncorrelated draft, 760 tokens reliably exercises >500 speculative rounds
    assert res.num_rounds >= 500, f"Expected >= 500 rounds, got {res.num_rounds}"
    engine.assert_invariants(seq_id)

    committed_len = engine.target_kv_manager.get_committed_len(seq_id)
    assert committed_len == engine.draft_kv_manager.get_committed_len(seq_id)
    assert committed_len == res.output_ids.shape[1] - 1

    expected_blocks = (committed_len + block_size - 1) // block_size
    assert len(engine.target_kv_manager.get_block_table(seq_id)) == expected_blocks
    assert len(engine.draft_kv_manager.get_block_table(seq_id)) == expected_blocks

    # Verify committed KV data matches a clean prefill of the committed prefix token-by-token
    clean_cache = Int8KVCachePool(
        num_layers=target.num_layers,
        num_blocks=expected_blocks,
        num_kv_heads=target.num_kv_heads,
        block_size=block_size,
        head_dim=target.head_dim,
        device="cpu",
    )
    assert clean_cache.block_manager.reserve_speculative(99, committed_len)
    clean_slots = clean_cache.compute_slot_mapping(99, 0, committed_len, device="cpu")
    clean_bt = clean_cache.build_block_table_tensor([99], device="cpu")
    clean_ctx = torch.tensor([committed_len], dtype=torch.int32)
    clean_pos = torch.arange(committed_len, dtype=torch.int64).unsqueeze(0)
    target.forward_step(res.output_ids[:, :committed_len], clean_pos, clean_cache, clean_slots, clean_bt, clean_ctx)
    clean_cache.block_manager.commit_and_rollback(99, committed_len)

    bt = engine.target_kv_manager.get_block_table(seq_id)
    for pos in range(committed_len):
        blk_spec = bt[pos // block_size]
        blk_clean = pos // block_size
        off = pos % block_size
        assert torch.equal(
            engine.target_kv_cache.k_cache[:, blk_spec, :, off, :],
            clean_cache.k_cache[:, blk_clean, :, off, :],
        ), f"K cache mismatch at committed position {pos}"
        assert torch.equal(
            engine.target_kv_cache.v_cache[:, blk_spec, :, off, :],
            clean_cache.v_cache[:, blk_clean, :, off, :],
        ), f"V cache mismatch at committed position {pos}"

    engine.free_sequence(seq_id)
    assert engine.target_kv_manager.num_free_blocks() == total_blocks
    assert engine.draft_kv_manager.num_free_blocks() == total_blocks
    engine.assert_invariants()


def test_oom_cleanup_leaves_zero_leaked_blocks() -> None:
    target = MockPagedCausalLM(seed=1, device="cpu")
    draft = MockPagedCausalLM(seed=2, device="cpu")

    # Small pool forces OOM mid-generation
    total_blocks = 4
    engine = SpeculativeEngine(
        target_model=target,
        draft_model=draft,
        target_num_blocks=total_blocks,
        draft_num_blocks=total_blocks,
        block_size=4,
    )
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)

    with pytest.raises(MemoryError):
        engine.generate(prompt, max_new_tokens=32, lookahead_k=4, temperature=0.0)

    # finally-block in generate() must release all blocks cleanly
    assert engine.target_kv_manager.num_free_blocks() == total_blocks
    assert engine.draft_kv_manager.num_free_blocks() == total_blocks
    assert engine.target_kv_manager.num_active_blocks() == 0
    assert engine.draft_kv_manager.num_active_blocks() == 0
    engine.assert_invariants()


def test_hf_paged_adapter_hook_structure_smoke() -> None:
    """Verify HFPagedModelAdapter attention hooking, RoPE, and SpeculativeEngine parity without transformers."""
    from types import SimpleNamespace
    import torch.nn as nn
    from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter

    class DummyRotary(nn.Module):
        def __init__(self, head_dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            freqs = position_ids.unsqueeze(-1).float() * self.inv_freq.view(1, 1, -1)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    class DummyAttn(nn.Module):
        def __init__(self, hidden: int, n_qh: int, n_kvh: int, head_dim: int) -> None:
            super().__init__()
            self.num_heads = n_qh
            self.num_key_value_heads = n_kvh
            self.head_dim = head_dim
            self.q_proj = nn.Linear(hidden, n_qh * head_dim, bias=True)
            self.k_proj = nn.Linear(hidden, n_kvh * head_dim, bias=True)
            self.v_proj = nn.Linear(hidden, n_kvh * head_dim, bias=True)
            self.o_proj = nn.Linear(n_qh * head_dim, hidden, bias=False)

        def forward(self, hidden_states, **kwargs):  # pragma: no cover - replaced by adapter hook
            raise RuntimeError("Original forward should be hooked by HFPagedModelAdapter")

    class DummyLayer(nn.Module):
        def __init__(self, hidden: int, n_qh: int, n_kvh: int, head_dim: int) -> None:
            super().__init__()
            self.self_attn = DummyAttn(hidden, n_qh, n_kvh, head_dim)

        def forward(self, hidden_states, position_embeddings=None, position_ids=None):
            attn_out, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
            )
            return hidden_states + attn_out

    class DummyCore(nn.Module):
        def __init__(self, vocab: int, hidden: int, n_layers: int, n_qh: int, n_kvh: int, head_dim: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.rotary_emb = DummyRotary(head_dim)
            self.layers = nn.ModuleList(
                [DummyLayer(hidden, n_qh, n_kvh, head_dim) for _ in range(n_layers)]
            )

        def forward(self, input_ids, position_ids):
            h = self.embed_tokens(input_ids)
            pos_emb = self.rotary_emb(h, position_ids)
            for layer in self.layers:
                h = layer(h, position_embeddings=pos_emb, position_ids=position_ids)
            return h

    class DummyCausalLM(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            torch.manual_seed(seed)
            self.config = SimpleNamespace(
                vocab_size=48,
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
            self.model = DummyCore(48, 32, 2, 4, 2, 8)
            self.lm_head = nn.Linear(32, 48, bias=False)

        def forward(self, input_ids, position_ids=None, **kwargs):
            h = self.model(input_ids=input_ids, position_ids=position_ids)
            return SimpleNamespace(logits=self.lm_head(h))

    target_adapter = HFPagedModelAdapter(DummyCausalLM(seed=11))
    draft_adapter = HFPagedModelAdapter(DummyCausalLM(seed=22))
    engine = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=16,
        draft_num_blocks=16,
        block_size=4,
    )
    prompt = torch.tensor([[1, 3, 5, 7]], dtype=torch.int64)
    base = engine.generate(prompt, max_new_tokens=28, lookahead_k=0, temperature=0.0)
    spec = engine.generate(prompt, max_new_tokens=28, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec.output_ids, base.output_ids)
    assert engine.target_kv_manager.num_free_blocks() == 16
    assert engine.draft_kv_manager.num_free_blocks() == 16


def test_hf_paged_adapter_cpu_smoke() -> None:
    """Optional smoke test for HFPagedModelAdapter if transformers is installed locally."""
    transformers = pytest.importorskip("transformers")

    cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    target_hf = transformers.Qwen2ForCausalLM(cfg).eval()
    draft_hf = transformers.Qwen2ForCausalLM(cfg).eval()

    target_adapter = __import__("spec_kv.models.hf_paged_adapter", fromlist=["HFPagedModelAdapter"]).HFPagedModelAdapter(target_hf)
    draft_adapter = __import__("spec_kv.models.hf_paged_adapter", fromlist=["HFPagedModelAdapter"]).HFPagedModelAdapter(draft_hf)

    engine = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=16,
        draft_num_blocks=16,
        block_size=4,
    )
    prompt = torch.tensor([[2, 4, 6, 8]], dtype=torch.int64)
    base = engine.generate(prompt, max_new_tokens=24, lookahead_k=0, temperature=0.0)
    spec = engine.generate(prompt, max_new_tokens=24, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec.output_ids, base.output_ids)
    assert engine.target_kv_manager.num_free_blocks() == 16
    assert engine.draft_kv_manager.num_free_blocks() == 16


def test_mismatched_padded_vocab_sizes() -> None:
    """Verify SpeculativeEngine slices logits to min(target.vocab_size, draft.vocab_size) cleanly."""
    # Case 1: Target has padded vocab (64) > Draft vocab (48), mimicking Qwen2.5-7B (152064) vs 0.5B (151936)
    target_padded = MockPagedCausalLM(vocab_size=64, seed=42, device="cpu")
    # Force high logit on token >= 48 in target so slicing to :48 is genuinely exercised
    with torch.no_grad():
        target_padded.lm_head[:, 48:] += 10.0
    draft_smaller = MockPagedCausalLM(vocab_size=48, seed=77, device="cpu")

    engine = SpeculativeEngine(
        target_model=target_padded,
        draft_model=draft_smaller,
        target_num_blocks=32,
        draft_num_blocks=32,
        block_size=4,
    )
    assert engine.vocab_size == 48

    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.int64)
    base = engine.generate(prompt, max_new_tokens=32, lookahead_k=0, temperature=0.0)
    spec = engine.generate(prompt, max_new_tokens=32, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec.output_ids, base.output_ids)
    assert int(spec.generated_ids.max().item()) < 48
    assert engine.target_kv_manager.num_free_blocks() == 32
    assert engine.draft_kv_manager.num_free_blocks() == 32

    # Case 2: Draft has larger padded vocab (64) > Target vocab (48)
    target_smaller = MockPagedCausalLM(vocab_size=48, seed=42, device="cpu")
    draft_padded = MockPagedCausalLM(vocab_size=64, seed=77, device="cpu")
    with torch.no_grad():
        draft_padded.lm_head[:, 48:] += 10.0

    engine2 = SpeculativeEngine(
        target_model=target_smaller,
        draft_model=draft_padded,
        target_num_blocks=32,
        draft_num_blocks=32,
        block_size=4,
    )
    assert engine2.vocab_size == 48
    base2 = engine2.generate(prompt, max_new_tokens=32, lookahead_k=0, temperature=0.0)
    spec2 = engine2.generate(prompt, max_new_tokens=32, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec2.output_ids, base2.output_ids)
    assert int(spec2.generated_ids.max().item()) < 48


def test_engine_generator_device_normalization() -> None:
    """Verify SpeculativeEngine accepts normalized equivalent devices and rejects mismatched ones."""
    target = MockPagedCausalLM(vocab_size=48, seed=42, device="cpu")
    draft = MockPagedCausalLM(vocab_size=48, seed=77, device="cpu")
    engine = SpeculativeEngine(target, draft, target_num_blocks=16, draft_num_blocks=16, block_size=4)

    gen_cpu = torch.Generator(device="cpu").manual_seed(123)
    res = engine.generate(
        torch.tensor([[1, 2, 3]], dtype=torch.int64),
        max_new_tokens=12,
        lookahead_k=3,
        temperature=0.8,
        generator=gen_cpu,
    )
    assert res.num_generated == 12
    assert engine.target_kv_manager.num_free_blocks() == 16
    assert engine.draft_kv_manager.num_free_blocks() == 16

    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            engine.generate(
                torch.tensor([[1, 2, 3]], dtype=torch.int64),
                max_new_tokens=4,
                lookahead_k=2,
                generator=torch.Generator(device="cuda"),
            )
