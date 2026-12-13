from __future__ import annotations

import ast
import inspect
import math
import textwrap
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from spec_kv.kv_cache import Int8KVCachePool


@dataclass
class PagedAttentionContext:
    """Per-forward execution context passed into hooked HuggingFace attention layers."""

    kv_cache: Int8KVCachePool
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [batch, num_heads, seq_len, head_dim]; cos, sin: [batch, seq_len, head_dim]
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _kv_write_int8_cpu_fallback(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    valid = slot_mapping >= 0
    if not valid.any():
        return
    block_size = k_cache.shape[2]
    slots = slot_mapping[valid].long()
    blks = slots // block_size
    offs = slots % block_size

    for src, cache, scales in ((k, k_cache, k_scales), (v, v_cache, v_scales)):
        x_f = src[valid].float()
        absmax = x_f.abs().amax(dim=-1)
        s_fp16 = torch.clamp(absmax / 127.0, min=eps).to(torch.float16)
        safe_s = torch.clamp(s_fp16.float(), min=eps).unsqueeze(-1)
        scaled = torch.clamp(x_f / safe_s, -127.0, 127.0)
        q_i8 = (
            torch.where(scaled >= 0.0, scaled + 0.5, scaled - 0.5)
            .to(torch.int32)
            .clamp(-127, 127)
            .to(torch.int8)
        )
        cache[blks, :, offs, :] = q_i8
        scales[blks, :, offs] = s_fp16


def _paged_causal_attn_int8_cpu_fallback(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    batch, q_len, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, _ = k_cache.shape
    gqa_group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q)

    for b in range(batch):
        total_ctx = int(context_lens[b].item())
        if total_ctx <= 0 or q_len == 0:
            continue
        num_blocks_b = (total_ctx + block_size - 1) // block_size
        blks = block_tables[b, :num_blocks_b].long()

        # [num_kv_heads, total_ctx, head_dim]
        k_deq = (
            (k_cache[blks].float() * k_scales[blks].float().unsqueeze(-1))
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, num_blocks_b * block_size, head_dim)[:, :total_ctx, :]
        )
        v_deq = (
            (v_cache[blks].float() * v_scales[blks].float().unsqueeze(-1))
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, num_blocks_b * block_size, head_dim)[:, :total_ctx, :]
        )

        q_b = q[b].float().permute(1, 0, 2)  # [num_q_heads, q_len, head_dim]
        scores = (
            torch.bmm(
                q_b.reshape(num_kv_heads, gqa_group * q_len, head_dim),
                k_deq.transpose(1, 2),
            )
            * sm_scale
        ).reshape(num_q_heads, q_len, total_ctx)

        prefix_len = total_ctx - q_len
        q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + prefix_len
        k_pos = torch.arange(total_ctx, device=q.device).unsqueeze(0)
        valid = k_pos <= q_pos  # [q_len, total_ctx]
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))

        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(valid.unsqueeze(0), probs, 0.0)
        attn = (
            torch.bmm(probs.reshape(num_kv_heads, gqa_group * q_len, total_ctx), v_deq)
            .reshape(num_q_heads, q_len, head_dim)
            .transpose(0, 1)
        )
        out[b] = attn.to(torch.float16)
    return out


def _detect_attn_return_arity(decoder_layer: nn.Module) -> int:
    """Detect whether decoder_layer.forward unpacks self.self_attn(...) into 2 or 3 values."""
    try:
        src = textwrap.dedent(inspect.getsource(type(decoder_layer).forward))
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                func = node.value.func
                if isinstance(func, ast.Attribute) and func.attr == "self_attn":
                    if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
                        return len(node.targets[0].elts)
    except (OSError, TypeError, SyntaxError):
        pass
    return 2


def _detect_layer_forward_kwargs(decoder_layer: nn.Module) -> dict[str, bool]:
    """Inspect decoder_layer.forward signature once so graph decode skips unsupported kwargs."""
    try:
        sig = inspect.signature(type(decoder_layer).forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        return {
            "attention_mask": has_var_kw or "attention_mask" in params,
            "use_cache": has_var_kw or "use_cache" in params,
            "position_ids": has_var_kw or "position_ids" in params,
            "position_embeddings": has_var_kw or "position_embeddings" in params,
        }
    except (OSError, TypeError, ValueError):
        return {
            "attention_mask": True,
            "use_cache": True,
            "position_ids": True,
            "position_embeddings": True,
        }


class HFPagedModelAdapter:
    """Hooks HuggingFace causal LMs (Qwen2/Llama/Mistral) to use our INT8 paged KV-cache kernels.

    Designed for Turing SM 7.5 GPUs (T4, FP16/INT8, no BF16 or FlashAttention-2). Leaves
    linear projections (including GPTQ-Int4 and AWQ quantized weights) completely intact.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model.eval()
        self.config = model.config

        core = getattr(model, "model", None)
        if core is None or not hasattr(core, "layers"):
            raise ValueError(
                "Expected HuggingFace CausalLM with .model.layers (e.g., Qwen2ForCausalLM, LlamaForCausalLM)"
            )
        self._core = core
        self._layers = core.layers

        self.num_layers = int(getattr(self.config, "num_hidden_layers", len(self._layers)))
        self.num_q_heads = int(self.config.num_attention_heads)
        self.num_kv_heads = int(getattr(self.config, "num_key_value_heads", self.num_q_heads))
        self.head_dim = int(
            getattr(self.config, "head_dim", self.config.hidden_size // self.num_q_heads)
        )
        self.vocab_size = int(self.config.vocab_size)
        self.device = next(model.parameters()).device

        self._active_ctx: PagedAttentionContext | None = None
        self._orig_forwards: list[Any] = []
        self._attn_return_arity = _detect_attn_return_arity(self._layers[0])
        self._layer_kw_flags = _detect_layer_forward_kwargs(self._layers[0])
        self._supports_graph_decode_body = all(
            hasattr(self._core, attr) for attr in ("embed_tokens", "rotary_emb", "layers", "norm")
        ) and hasattr(self.model, "lm_head")

        self._cuda_kv_write = None
        self._cuda_paged_attn = None
        self._cuda_paged_causal_attn = None
        if self.device.type == "cuda":
            from spec_kv.kernels.kv_write_int8 import kv_write_int8
            from spec_kv.kernels.paged_attn_int8 import paged_attention_int8, paged_causal_attention_int8

            self._cuda_kv_write = kv_write_int8
            self._cuda_paged_attn = paged_attention_int8
            self._cuda_paged_causal_attn = paged_causal_attention_int8

        self._install_hooks()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
        load_in_4bit: bool = False,
        **hf_kwargs: Any,
    ) -> HFPagedModelAdapter:
        """Load a HuggingFace causal LM in FP16 eager mode (optionally BitsAndBytes 4-bit NF4) and wrap it."""
        from transformers import AutoModelForCausalLM

        if dtype == torch.bfloat16:
            raise ValueError("T4 (SM 7.5) does not natively support BF16; use torch.float16")

        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "attn_implementation": "eager",
            "low_cpu_mem_usage": True,
        }
        kwargs.update(hf_kwargs)

        if load_in_4bit and "quantization_config" not in kwargs:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )

        if "device_map" not in kwargs:
            target_dev = torch.device(device)
            if target_dev.type == "cuda":
                dev_idx = 0 if target_dev.index is None else target_dev.index
                kwargs["device_map"] = {"": f"cuda:{dev_idx}"}
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
        if "device_map" not in kwargs:
            model = model.to(device)
        return cls(model)

    def _install_hooks(self) -> None:
        if self._orig_forwards:
            return
        for layer_idx, layer in enumerate(self._layers):
            attn = layer.self_attn
            self._orig_forwards.append((attn, attn.forward))
            attn.forward = self._make_paged_attn_forward(layer_idx, attn, attn.forward)

    def remove_hooks(self) -> None:
        for attn, orig_forward in self._orig_forwards:
            attn.forward = orig_forward
        self._orig_forwards.clear()

    def _make_paged_attn_forward(
        self,
        layer_idx: int,
        attn: nn.Module,
        orig_forward: Any,
    ):
        num_q_heads = int(getattr(attn, "num_heads", self.num_q_heads))
        num_kv_heads = int(getattr(attn, "num_key_value_heads", self.num_kv_heads))
        head_dim = int(getattr(attn, "head_dim", self.head_dim))
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(head_dim)))
        return_arity = self._attn_return_arity

        def paged_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            past_key_value: Any = None,
            cache_position: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ):
            ctx = self._active_ctx
            if ctx is None:
                return orig_forward(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    cache_position=cache_position,
                    position_ids=position_ids,
                    **kwargs,
                )

            batch_size, q_len, _ = hidden_states.shape
            input_dtype = hidden_states.dtype

            query_states = attn.q_proj(hidden_states)
            key_states = attn.k_proj(hidden_states)
            value_states = attn.v_proj(hidden_states)

            query_states = query_states.view(batch_size, q_len, num_q_heads, head_dim).transpose(1, 2)
            key_states = key_states.view(batch_size, q_len, num_kv_heads, head_dim).transpose(1, 2)
            value_states = value_states.view(batch_size, q_len, num_kv_heads, head_dim).transpose(1, 2)

            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                query_states = attn.q_norm(query_states)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                key_states = attn.k_norm(key_states)

            if position_embeddings is None:
                if hasattr(attn, "rotary_emb"):
                    cos, sin = attn.rotary_emb(value_states, position_ids)
                elif hasattr(self._core, "rotary_emb"):
                    cos, sin = self._core.rotary_emb(value_states, position_ids)
                else:
                    raise RuntimeError("Could not locate rotary_emb on attention module or base model")
            else:
                cos, sin = position_embeddings

            query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

            # Write newly projected K/V tokens to INT8 paged pool
            k_flat = key_states.transpose(1, 2).reshape(batch_size * q_len, num_kv_heads, head_dim).to(torch.float16).contiguous()
            v_flat = value_states.transpose(1, 2).reshape(batch_size * q_len, num_kv_heads, head_dim).to(torch.float16).contiguous()

            k_cache_l, v_cache_l, k_scales_l, v_scales_l = ctx.kv_cache.layer_tensors(layer_idx)

            if k_flat.device.type == "cuda":
                kv_write_fn = self._cuda_kv_write
                paged_attn_fn = self._cuda_paged_attn
                paged_causal_fn = self._cuda_paged_causal_attn
                if kv_write_fn is None or paged_attn_fn is None or paged_causal_fn is None:
                    from spec_kv.kernels.kv_write_int8 import kv_write_int8
                    from spec_kv.kernels.paged_attn_int8 import paged_attention_int8, paged_causal_attention_int8

                    kv_write_fn = kv_write_int8
                    paged_attn_fn = paged_attention_int8
                    paged_causal_fn = paged_causal_attention_int8

                kv_write_fn(k_flat, v_flat, k_cache_l, v_cache_l, k_scales_l, v_scales_l, ctx.slot_mapping)
                q_in = query_states.transpose(1, 2).to(torch.float16).contiguous()
                if q_len == 1:
                    attn_out = paged_attn_fn(
                        q_in.squeeze(1),
                        k_cache_l,
                        v_cache_l,
                        k_scales_l,
                        v_scales_l,
                        ctx.block_tables,
                        ctx.context_lens,
                        sm_scale=scaling,
                    ).unsqueeze(1)
                else:
                    attn_out = paged_causal_fn(
                        q_in,
                        k_cache_l,
                        v_cache_l,
                        k_scales_l,
                        v_scales_l,
                        ctx.block_tables,
                        ctx.context_lens,
                        sm_scale=scaling,
                    )
            else:
                _kv_write_int8_cpu_fallback(
                    k_flat, v_flat, k_cache_l, v_cache_l, k_scales_l, v_scales_l, ctx.slot_mapping
                )
                q_in = query_states.transpose(1, 2).to(torch.float16).contiguous()
                attn_out = _paged_causal_attn_int8_cpu_fallback(
                    q_in,
                    k_cache_l,
                    v_cache_l,
                    k_scales_l,
                    v_scales_l,
                    ctx.block_tables,
                    ctx.context_lens,
                    sm_scale=scaling,
                )

            attn_out = attn_out.reshape(batch_size, q_len, num_q_heads * head_dim).to(input_dtype)
            proj_out = attn.o_proj(attn_out)

            if return_arity == 3:
                return proj_out, None, past_key_value
            return proj_out, None

        return paged_forward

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
        """Run one forward pass through the wrapped HF model using our INT8 paged KV pool."""
        prev_ctx = self._active_ctx
        self._active_ctx = PagedAttentionContext(
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )
        try:
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            return outputs.logits
        finally:
            self._active_ctx = prev_ctx

    @torch.inference_mode()
    def forward_decode_graph_body(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Int8KVCachePool,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe single-token decode path bypassing HF dynamic causal mask ops."""
        if input_ids.shape[1] != 1 or not self._supports_graph_decode_body:
            return self.forward_step(
                input_ids=input_ids,
                position_ids=position_ids,
                kv_cache=kv_cache,
                slot_mapping=slot_mapping,
                block_tables=block_tables,
                context_lens=context_lens,
            )

        prev_ctx = self._active_ctx
        self._active_ctx = PagedAttentionContext(
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )
        try:
            hidden_states = self._core.embed_tokens(input_ids)
            position_embeddings = self._core.rotary_emb(hidden_states, position_ids)

            layer_kwargs: dict[str, Any] = {}
            if self._layer_kw_flags["attention_mask"]:
                layer_kwargs["attention_mask"] = None
            if self._layer_kw_flags["position_ids"]:
                layer_kwargs["position_ids"] = position_ids
            if self._layer_kw_flags["use_cache"]:
                layer_kwargs["use_cache"] = False
            if self._layer_kw_flags["position_embeddings"]:
                layer_kwargs["position_embeddings"] = position_embeddings

            for layer in self._layers:
                layer_out = layer(hidden_states, **layer_kwargs)
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            hidden_states = self._core.norm(hidden_states)
            return self.model.lm_head(hidden_states)
        finally:
            self._active_ctx = prev_ctx
