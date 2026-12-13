from __future__ import annotations

import pytest
import torch

from spec_kv.kv_cache import Int8KVCachePool
from spec_kv.models.cuda_graph_runner import CUDAGraphDraftRunner
from spec_kv.speculative.engine import SpeculativeEngine
from tests.test_speculative_rollback import MockPagedCausalLM


def test_cuda_graph_runner_validation_and_cpu_fallback() -> None:
    model = MockPagedCausalLM(vocab_size=48, num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16, seed=11)
    kv_cache = Int8KVCachePool(
        num_layers=model.num_layers,
        num_blocks=32,
        num_kv_heads=model.num_kv_heads,
        block_size=4,
        head_dim=model.head_dim,
        device="cpu",
    )

    with pytest.raises(ValueError):
        CUDAGraphDraftRunner(model, kv_cache, batch_sizes=())
    with pytest.raises(ValueError):
        CUDAGraphDraftRunner(model, kv_cache, batch_sizes=(0, 1))
    with pytest.raises(ValueError):
        CUDAGraphDraftRunner(model, kv_cache, warmup_steps=0)
    with pytest.raises(ValueError):
        CUDAGraphDraftRunner(model, kv_cache, max_num_blocks=0)

    runner = CUDAGraphDraftRunner(model, kv_cache, batch_sizes=(1, 2), max_num_blocks=16, warmup_steps=2)
    assert runner.device == model.device
    assert runner.vocab_size == model.vocab_size
    assert runner.num_layers == model.num_layers
    assert runner.num_kv_heads == model.num_kv_heads
    assert runner.head_dim == model.head_dim

    # On CPU, capture() stays uncaptured cleanly and forward_step delegates to eager model
    runner.capture()
    assert runner.is_captured() is False
    assert runner.is_captured(1) is False

    bm = kv_cache.block_manager
    assert bm.reserve_speculative(1, 5)
    bm.commit_and_rollback(1, 5)
    slots = kv_cache.compute_slot_mapping(1, 0, 5, device="cpu")
    bt = kv_cache.build_block_table_tensor([1], device="cpu")
    ctx = torch.tensor([5], dtype=torch.int32)
    in_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    pos_ids = torch.arange(5, dtype=torch.int64).unsqueeze(0)

    # q_len > 1 prefill delegates cleanly
    logits_runner = runner.forward_step(in_ids, pos_ids, kv_cache, slots, bt, ctx)
    assert logits_runner.shape == (1, 5, model.vocab_size)

    # Uncaptured batch size (B=3) and oversized block table (width > max_num_blocks) delegate cleanly
    assert bm.reserve_speculative(2, 5)
    bm.commit_and_rollback(2, 5)
    bt_wide = torch.zeros((1, 20), dtype=torch.int32)
    bt_wide[:, : bt.shape[1]] = bt
    logits_wide = runner.forward_step(
        torch.tensor([[6]], dtype=torch.int64),
        torch.tensor([[4]], dtype=torch.int64),
        kv_cache,
        kv_cache.compute_slot_mapping(1, 4, 1, device="cpu"),
        bt_wide,
        torch.tensor([5], dtype=torch.int32),
    )
    assert logits_wide.shape == (1, 1, model.vocab_size)

    bm.free_sequence(1)
    bm.free_sequence(2)
    assert bm.verify_invariants()


def test_hf_adapter_graph_decode_body_without_transformers() -> None:
    """Verify forward_decode_graph_body matches forward_step on a Qwen2/Llama-shaped module on CPU."""
    from types import SimpleNamespace
    import torch.nn as nn
    from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter

    class Rotary(nn.Module):
        def __init__(self, head_dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            freqs = position_ids.unsqueeze(-1).float() * self.inv_freq.view(1, 1, -1)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    class Attn(nn.Module):
        def __init__(self, hidden: int, n_qh: int, n_kvh: int, head_dim: int) -> None:
            super().__init__()
            self.num_heads = n_qh
            self.num_key_value_heads = n_kvh
            self.head_dim = head_dim
            self.q_proj = nn.Linear(hidden, n_qh * head_dim, bias=True)
            self.k_proj = nn.Linear(hidden, n_kvh * head_dim, bias=True)
            self.v_proj = nn.Linear(hidden, n_kvh * head_dim, bias=True)
            self.o_proj = nn.Linear(n_qh * head_dim, hidden, bias=False)

        def forward(self, hidden_states, **kwargs):  # pragma: no cover
            raise RuntimeError("Should be hooked")

    class Layer(nn.Module):
        def __init__(self, hidden: int, n_qh: int, n_kvh: int, head_dim: int) -> None:
            super().__init__()
            self.self_attn = Attn(hidden, n_qh, n_kvh, head_dim)

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            position_embeddings=None,
        ):
            attn_out, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
            )
            return hidden_states + attn_out

    class Core(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(48, 32)
            self.rotary_emb = Rotary(8)
            self.layers = nn.ModuleList([Layer(32, 4, 2, 8) for _ in range(2)])
            self.norm = nn.LayerNorm(32)

        def forward(self, input_ids, position_ids):
            h = self.embed_tokens(input_ids)
            pos_emb = self.rotary_emb(h, position_ids)
            for layer in self.layers:
                h = layer(h, position_ids=position_ids, position_embeddings=pos_emb)
            return self.norm(h)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(77)
            self.config = SimpleNamespace(
                vocab_size=48,
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
            self.model = Core()
            self.lm_head = nn.Linear(32, 48, bias=False)

        def forward(self, input_ids, position_ids=None, **kwargs):
            return SimpleNamespace(logits=self.lm_head(self.model(input_ids, position_ids)))

    adapter = HFPagedModelAdapter(Model())
    assert adapter._supports_graph_decode_body is True
    cache = Int8KVCachePool(2, 16, 2, 4, 8, device="cpu")
    bm = cache.block_manager
    assert bm.reserve_speculative(1, 5)
    adapter.forward_step(
        torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
        torch.arange(4, dtype=torch.int64).unsqueeze(0),
        cache,
        cache.compute_slot_mapping(1, 0, 4, device="cpu"),
        cache.build_block_table_tensor([1], device="cpu"),
        torch.tensor([4], dtype=torch.int32),
    )
    bm.commit_and_rollback(1, 4)

    assert bm.reserve_speculative(1, 1)
    in_t = torch.tensor([[5]], dtype=torch.int64)
    pos_t = torch.tensor([[4]], dtype=torch.int64)
    slot_t = cache.compute_slot_mapping(1, 4, 1, device="cpu")
    bt_t = cache.build_block_table_tensor([1], device="cpu")
    ctx_t = torch.tensor([5], dtype=torch.int32)

    out_std = adapter.forward_step(in_t, pos_t, cache, slot_t, bt_t, ctx_t)
    out_graph = adapter.forward_decode_graph_body(in_t, pos_t, cache, slot_t, bt_t, ctx_t)
    assert torch.allclose(out_graph, out_std, atol=1e-5, rtol=1e-5)
    bm.free_sequence(1)
    assert bm.verify_invariants()


def test_speculative_engine_with_cuda_graph_flag_cpu_parity() -> None:
    target = MockPagedCausalLM(vocab_size=48, seed=42, device="cpu")
    draft = MockPagedCausalLM(vocab_size=48, seed=42, logit_perturbation=0.3, device="cpu")

    engine_eager = SpeculativeEngine(
        target_model=target,
        draft_model=draft,
        target_num_blocks=64,
        draft_num_blocks=64,
        block_size=4,
        use_cuda_graph_draft=False,
    )
    engine_cg_flag = SpeculativeEngine(
        target_model=target,
        draft_model=draft,
        target_num_blocks=64,
        draft_num_blocks=64,
        block_size=4,
        use_cuda_graph_draft=True,
        cuda_graph_batch_sizes=(1, 2),
    )
    assert isinstance(engine_cg_flag.draft_model, CUDAGraphDraftRunner)

    prompt = torch.tensor([[1, 4, 9, 16, 25]], dtype=torch.int64)
    base = engine_eager.generate(prompt, max_new_tokens=64, lookahead_k=0, temperature=0.0)
    spec = engine_cg_flag.generate(prompt, max_new_tokens=64, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec.output_ids, base.output_ids)
    assert engine_cg_flag.target_kv_manager.num_free_blocks() == 64
    assert engine_cg_flag.draft_kv_manager.num_free_blocks() == 64
    engine_cg_flag.assert_invariants()


def test_hf_graph_safe_decode_body_parity() -> None:
    """Verify forward_decode_graph_body matches standard forward_step on Qwen2ForCausalLM (CPU/CUDA)."""
    transformers = pytest.importorskip("transformers")
    from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    atol = 1e-2 if dtype == torch.float16 else 1e-4

    cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf_model = transformers.Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    adapter = HFPagedModelAdapter(hf_model)

    cache = Int8KVCachePool(
        num_layers=adapter.num_layers,
        num_blocks=16,
        num_kv_heads=adapter.num_kv_heads,
        block_size=4,
        head_dim=adapter.head_dim,
        device=device,
    )
    bm = cache.block_manager

    # Prefill 5 tokens for seq 1 and 3 tokens for seq 2
    assert bm.reserve_speculative(1, 5)
    assert bm.reserve_speculative(2, 3)
    adapter.forward_step(
        torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64, device=device),
        torch.arange(5, dtype=torch.int64, device=device).unsqueeze(0),
        cache,
        cache.compute_slot_mapping(1, 0, 5, device=device),
        cache.build_block_table_tensor([1], device=device),
        torch.tensor([5], dtype=torch.int32, device=device),
    )
    adapter.forward_step(
        torch.tensor([[10, 11, 12]], dtype=torch.int64, device=device),
        torch.arange(3, dtype=torch.int64, device=device).unsqueeze(0),
        cache,
        cache.compute_slot_mapping(2, 0, 3, device=device),
        cache.build_block_table_tensor([2], device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
    )
    bm.commit_and_rollback(1, 5)
    bm.commit_and_rollback(2, 3)

    # Compare single-token decode at B=2 across both paths
    assert bm.reserve_speculative(1, 1)
    assert bm.reserve_speculative(2, 1)
    in_ids = torch.tensor([[6], [13]], dtype=torch.int64, device=device)
    pos_ids = torch.tensor([[5], [3]], dtype=torch.int64, device=device)
    slots = torch.cat(
        [
            cache.compute_slot_mapping(1, 5, 1, device=device),
            cache.compute_slot_mapping(2, 3, 1, device=device),
        ]
    )
    bt = cache.build_block_table_tensor([1, 2], device=device)
    ctx = torch.tensor([6, 4], dtype=torch.int32, device=device)

    logits_std = adapter.forward_step(in_ids, pos_ids, cache, slots, bt, ctx)
    logits_graph = adapter.forward_decode_graph_body(in_ids, pos_ids, cache, slots, bt, ctx)
    assert logits_graph.shape == logits_std.shape
    assert torch.allclose(logits_graph, logits_std, atol=atol, rtol=atol)

    bm.free_sequence(1)
    bm.free_sequence(2)
    assert bm.verify_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_capture_replay_and_rollback_parity() -> None:
    transformers = pytest.importorskip("transformers")
    from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter

    device = torch.device("cuda")
    cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf_model = transformers.Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()
    adapter = HFPagedModelAdapter(hf_model)

    block_size = 4
    total_blocks = 32
    kv_cache = Int8KVCachePool(
        num_layers=adapter.num_layers,
        num_blocks=total_blocks,
        num_kv_heads=adapter.num_kv_heads,
        block_size=block_size,
        head_dim=adapter.head_dim,
        device=device,
    )
    bm = kv_cache.block_manager

    # Snapshot block 0 before capture to confirm capture leaves zero side effects
    k0_before = kv_cache.k_cache[:, 0].clone()
    v0_before = kv_cache.v_cache[:, 0].clone()

    runner = CUDAGraphDraftRunner(
        model=adapter,
        kv_cache=kv_cache,
        batch_sizes=(1, 2),
        max_num_blocks=16,
        warmup_steps=3,
    )
    runner.capture()
    assert runner.is_captured(1)
    assert runner.is_captured(2)
    assert not runner.is_captured(4)
    assert torch.equal(kv_cache.k_cache[:, 0], k0_before)
    assert torch.equal(kv_cache.v_cache[:, 0], v0_before)
    assert bm.verify_invariants()

    # Prefill seq 1 (len=5) and verify multi-step replay + block boundary crossing + rollback parity
    assert bm.reserve_speculative(1, 5)
    prompt = torch.tensor([[2, 4, 6, 8, 10]], dtype=torch.int64, device=device)
    runner.forward_step(
        prompt,
        torch.arange(5, dtype=torch.int64, device=device).unsqueeze(0),
        kv_cache,
        kv_cache.compute_slot_mapping(1, 0, 5, device=device),
        kv_cache.build_block_table_tensor([1], device=device),
        torch.tensor([5], dtype=torch.int32, device=device),
    )
    bm.commit_and_rollback(1, 5)

    # Draft 4 steps across block boundary (pos 5..8 -> allocates 2 new blocks), compare against eager
    assert bm.reserve_speculative(1, 4)
    for pos, tok in ((5, 12), (6, 14), (7, 16), (8, 18)):
        in_t = torch.tensor([[tok]], dtype=torch.int64, device=device)
        pos_t = torch.tensor([[pos]], dtype=torch.int64, device=device)
        slot_t = kv_cache.compute_slot_mapping(1, pos, 1, device=device)
        bt_t = kv_cache.build_block_table_tensor([1], device=device)
        ctx_t = torch.tensor([pos + 1], dtype=torch.int32, device=device)

        logits_cg = runner.forward_step(in_t, pos_t, kv_cache, slot_t, bt_t, ctx_t)
        logits_eager = adapter.forward_step(in_t, pos_t, kv_cache, slot_t, bt_t, ctx_t)
        assert torch.allclose(logits_cg, logits_eager, atol=1e-2, rtol=1e-2)

    # Rollback to accept only 1 token (pos=6) and verify replay still matches after block recycling
    bm.commit_and_rollback(1, 1)
    assert bm.verify_invariants()
    assert bm.reserve_speculative(1, 2)
    for pos, tok in ((6, 20), (7, 22)):
        in_t = torch.tensor([[tok]], dtype=torch.int64, device=device)
        pos_t = torch.tensor([[pos]], dtype=torch.int64, device=device)
        slot_t = kv_cache.compute_slot_mapping(1, pos, 1, device=device)
        bt_t = kv_cache.build_block_table_tensor([1], device=device)
        ctx_t = torch.tensor([pos + 1], dtype=torch.int32, device=device)

        logits_cg = runner.forward_step(in_t, pos_t, kv_cache, slot_t, bt_t, ctx_t)
        logits_eager = adapter.forward_step(in_t, pos_t, kv_cache, slot_t, bt_t, ctx_t)
        assert torch.allclose(logits_cg, logits_eager, atol=1e-2, rtol=1e-2)

    bm.free_sequence(1)
    assert bm.num_free_blocks() == total_blocks
    assert bm.verify_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_speculative_engine_end_to_end_gpu() -> None:
    transformers = pytest.importorskip("transformers")
    from spec_kv.models.hf_paged_adapter import HFPagedModelAdapter

    device = torch.device("cuda")
    cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    torch.manual_seed(123)
    target_hf = transformers.Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()
    draft_hf = transformers.Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()

    target_adapter = HFPagedModelAdapter(target_hf)
    draft_adapter = HFPagedModelAdapter(draft_hf)

    engine_eager = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=32,
        draft_num_blocks=32,
        block_size=4,
        use_cuda_graph_draft=False,
    )
    engine_cg = SpeculativeEngine(
        target_model=target_adapter,
        draft_model=draft_adapter,
        target_num_blocks=32,
        draft_num_blocks=32,
        block_size=4,
        use_cuda_graph_draft=True,
        cuda_graph_batch_sizes=(1,),
    )
    assert engine_cg.draft_model.is_captured(1)

    prompt = torch.tensor([[1, 3, 5, 7, 9]], dtype=torch.int64, device=device)
    base = engine_eager.generate(prompt, max_new_tokens=32, lookahead_k=0, temperature=0.0)
    spec = engine_cg.generate(prompt, max_new_tokens=32, lookahead_k=4, temperature=0.0)
    assert torch.equal(spec.output_ids, base.output_ids)
    assert engine_cg.target_kv_manager.num_free_blocks() == 32
    assert engine_cg.draft_kv_manager.num_free_blocks() == 32
    engine_cg.assert_invariants()
