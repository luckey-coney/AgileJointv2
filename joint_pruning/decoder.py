"""One-pass Llama prefill with genuinely layer-local, potentially unequal KV caches.

Weights, RMSNorm, MLP, RoPE and GQA helpers are reused from Transformers 4.37.2.
The layer forward follows LlamaSdpaAttention/LlamaDecoderLayer at:
https://github.com/huggingface/transformers/blob/345b9b1a6a308a1fa6559251eb33ead2211240ac/src/transformers/models/llama/modeling_llama.py

Unlike DynamicCache, no layer's cache length determines another layer's RoPE
table size. Original sequence positions are retained after pruning; decoding
starts at the ORIGINAL prompt length. Early layers retain the full prefill KV,
late layers store only the shortened prefill KV. No padding or masked full KV
is used to simulate compression. Supports eval, batch=1, unpadded prefill and
one-token cached decode only. No beams, TP, quantization or scaled RoPE.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable


@dataclass
class LayerCache:
    key: Any
    value: Any
    positions: Any


@dataclass
class DecoderState:
    layers: list[LayerCache]
    original_prompt_length: int
    next_position: int
    kept_positions: list[int]
    selected_indices: list[int]


@dataclass
class PrefillResult:
    logits: Any
    hidden_states: Any
    state: DecoderState
    raw_relevance: Any
    timings_ms: dict[str, float]


class LayerwiseDecoder:
    """Reuse one loaded model and run each prefill layer exactly once."""

    def __init__(self, model):
        import torch
        import transformers
        from transformers.models.llama.modeling_llama import (
            LlamaAttention, LlamaDecoderLayer, LlamaRotaryEmbedding,
            apply_rotary_pos_emb, repeat_kv,
        )
        if transformers.__version__ != "4.37.2":
            raise RuntimeError("LayerwiseDecoder requires transformers==4.37.2")
        self.torch = torch
        self.apply_rotary = apply_rotary_pos_emb
        self.repeat_kv = repeat_kv
        self.model = model
        self.backbone = model.get_model() if callable(getattr(model, "get_model", None)) else model.model
        self.layers = self.backbone.layers
        self.context_length = int(model.config.max_position_embeddings)
        if model.training or any(layer.training for layer in self.layers):
            raise ValueError("LayerwiseDecoder requires model.eval()")
        if getattr(model.config, "pretraining_tp", 1) != 1 or model.config.rope_scaling is not None:
            raise ValueError("Only pretraining_tp=1 and unscaled RoPE are supported")
        if model.config.model_type not in {"llama", "llava", "llava_llama"}:
            raise ValueError("Only native Llama/LLaVA architecture is supported")
        if not self.layers:
            raise ValueError("The model has no decoder layers")
        for layer in self.layers:
            attention = layer.self_attn
            if not isinstance(layer, LlamaDecoderLayer) or not isinstance(attention, LlamaAttention):
                raise ValueError("Only native Llama decoder layers/attention are supported")
            if type(attention.rotary_emb) is not LlamaRotaryEmbedding:
                raise ValueError("Only original unscaled LlamaRotaryEmbedding is supported")
            if any(type(getattr(attention, name)) is not torch.nn.Linear
                   for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
                raise ValueError("Quantized or replacement attention projections are unsupported")
            if attention.num_heads != attention.num_key_value_heads * attention.num_key_value_groups:
                raise ValueError("Invalid native GQA head dimensions")
        first = self.layers[0].self_attn.q_proj.weight
        self.device, self.dtype = first.device, first.dtype
        if self.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Unsupported floating-point model dtype")
        if any(p.device != self.device or p.dtype != self.dtype for p in self.backbone.parameters()):
            raise ValueError("All backbone parameters must use one device and dtype; no device_map sharding")

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    @staticmethod
    def _indices(name, values, length, *, allow_empty=False):
        if not isinstance(values, list) or (not values and not allow_empty):
            raise ValueError(f"{name} must be a {'possibly empty' if allow_empty else 'nonempty'} list")
        if any(type(i) is not int or i < 0 or i >= length for i in values):
            raise ValueError(f"{name} contains an invalid index")
        if values != sorted(set(values)):
            raise ValueError(f"{name} must be sorted and unique")

    def _question_relevance(self, q, k, question, visual, chunk_size=32):
        """FP32 softmax over ALL causal keys; retain only requested visual columns."""
        torch = self.torch
        visual_idx = torch.tensor(visual, device=self.device, dtype=torch.long)
        key_idx = torch.arange(k.shape[-2], device=self.device)
        total = torch.zeros(len(visual), device=self.device, dtype=torch.float32)
        for start in range(0, len(question), chunk_size):
            indices = torch.tensor(question[start:start + chunk_size], device=self.device)
            scores = q.index_select(2, indices).float() @ k.float().transpose(-1, -2)
            scores /= math.sqrt(q.shape[-1])
            scores.masked_fill_(key_idx[None, :] > indices[:, None], float("-inf"))
            probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
            total += probabilities.index_select(-1, visual_idx).sum((0, 1, 2))
        return total / (q.shape[1] * len(question))

    def _layer(self, layer, hidden, positions, rope_length, past=None, question=None, visual=None):
        torch = self.torch
        attention = layer.self_attn
        residual = hidden
        normalized = layer.input_layernorm(hidden)
        length = hidden.shape[1]
        q = attention.q_proj(normalized).view(1, length, attention.num_heads, attention.head_dim).transpose(1, 2)
        k = attention.k_proj(normalized).view(1, length, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        v = attention.v_proj(normalized).view(1, length, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        # Native 4.37.2 indexes these lookup tables with position_ids. Sparse
        # positions require max(original_position)+1, never the shortened KV size.
        cos, sin = attention.rotary_emb(v, seq_len=rope_length)
        q, k = self.apply_rotary(q, k, cos, sin, positions)
        if past is not None:
            k = torch.cat((past.key, k), dim=2)
            v = torch.cat((past.value, v), dim=2)
            all_positions = torch.cat((past.positions, positions), dim=1)
        else:
            all_positions = positions
        cache = LayerCache(k, v, all_positions)
        repeated_k = self.repeat_kv(k, attention.num_key_value_groups)
        repeated_v = self.repeat_kv(v, attention.num_key_value_groups)
        relevance, probe_ms = None, 0.0
        if question is not None:
            self.synchronize()
            started = time.perf_counter()
            relevance = self._question_relevance(q, repeated_k, question, visual)
            self.synchronize()
            probe_ms = (time.perf_counter() - started) * 1000
        # Prefill: ordered full/short sequence, causal by index. Decode: the single
        # new query sees every cached key plus itself, so is_causal must be False.
        output = torch.nn.functional.scaled_dot_product_attention(
            q, repeated_k, repeated_v, attn_mask=None, dropout_p=0.0,
            is_causal=(past is None and length > 1),
        )
        output = output.transpose(1, 2).contiguous().reshape(1, length, attention.hidden_size)
        hidden = residual + attention.o_proj(output)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return hidden, cache, relevance, probe_ms

    def prefill(self, inputs_embeds, visual_positions, question_positions, prune_layer,
                select_callback: Callable[[Any], list[int]]) -> PrefillResult:
        """Select after layer L using H_L; L=0 is the fixed visual-only baseline.

        Callback sees raw question→visual attention (or None for L=0), and returns
        sorted original visual indices. It is called once. No layer is replayed.
        """
        torch = self.torch
        if (not torch.is_tensor(inputs_embeds) or inputs_embeds.ndim != 3
                or inputs_embeds.shape[0] != 1 or inputs_embeds.shape[1] == 0):
            raise ValueError("inputs_embeds must be a nonempty unpadded [1, sequence, hidden] tensor")
        if inputs_embeds.device != self.device or inputs_embeds.dtype != self.dtype:
            raise ValueError("inputs_embeds device/dtype must match model weights")
        length = inputs_embeds.shape[1]
        if inputs_embeds.shape[2] != self.model.config.hidden_size or length > self.context_length:
            raise ValueError("Input width/context length is incompatible with model")
        if type(prune_layer) is not int or not 0 <= prune_layer <= len(self.layers):
            raise ValueError("prune_layer must be between 0 and the number of decoder layers")
        self._indices("visual_positions", visual_positions, length)
        self._indices("question_positions", question_positions, length, allow_empty=(prune_layer == 0))
        if set(visual_positions) & set(question_positions):
            raise ValueError("Question and visual positions overlap")
        if length - 1 in visual_positions:
            raise ValueError("Generation prompt must end in a retained text/special token")
        if not bool(torch.isfinite(inputs_embeds).all()):
            raise ValueError("Input embeddings contain nonfinite values")
        caches, raw_relevance = [], None
        timings = {"shallow": 0.0, "probe": 0.0, "selection": 0.0, "remainder": 0.0}
        hidden = inputs_embeds
        positions = torch.arange(length, device=self.device, dtype=torch.long).unsqueeze(0)

        def select_and_gather(h):
            nonlocal positions
            self.synchronize()
            started = time.perf_counter()
            selected = select_callback(raw_relevance)
            self._indices("Selected indices", selected, len(visual_positions), allow_empty=True)
            retained_visual = {visual_positions[i] for i in selected}
            original_visual = set(visual_positions)
            keep = [i for i in range(length) if i not in original_visual or i in retained_visual]
            gather = torch.tensor(keep, device=self.device, dtype=torch.long)
            # This gathers CURRENT H_L, not original projected visual embeddings.
            h = h.index_select(1, gather)
            positions = positions.index_select(1, gather)
            self.synchronize()
            timings["selection"] = (time.perf_counter() - started) * 1000
            return h, selected, keep

        with torch.inference_mode():
            if prune_layer == 0:
                hidden, selected, keep = select_and_gather(hidden)
            self.synchronize()
            started = time.perf_counter()
            for i, layer in enumerate(self.layers):
                capture = i + 1 == prune_layer
                hidden, cache, relevance, probe_ms = self._layer(
                    layer, hidden, positions, length,
                    question=question_positions if capture else None,
                    visual=visual_positions if capture else None,
                )
                caches.append(cache)
                if capture:
                    raw_relevance = relevance
                    self.synchronize()
                    timings["probe"] = probe_ms
                    timings["shallow"] = (time.perf_counter() - started) * 1000 - probe_ms
                    hidden, selected, keep = select_and_gather(hidden)
                    started = time.perf_counter()
            hidden = self.backbone.norm(hidden)
            logits = self.model.lm_head(hidden[:, -1:]).float()
            self.synchronize()
            timings["remainder"] = (time.perf_counter() - started) * 1000
        state = DecoderState(caches, length, length, keep, selected)
        return PrefillResult(logits, hidden, state, raw_relevance, timings)

    def decode(self, token_ids, state: DecoderState):
        """Advance every layer's own cache with one token at its original position."""
        torch = self.torch
        if not torch.is_tensor(token_ids) or token_ids.shape != (1, 1) or token_ids.dtype != torch.long:
            raise ValueError("decode requires exactly one integer token [1,1]; batching/beams unsupported")
        if token_ids.device != self.device:
            raise ValueError("decode token device differs from model")
        if state.next_position >= self.context_length:
            raise ValueError("Original decode position exceeds model context")
        if len(state.layers) != len(self.layers):
            raise ValueError("Cache does not match the decoder layer count")
        with torch.inference_mode():
            hidden = self.backbone.embed_tokens(token_ids)
            positions = torch.tensor([[state.next_position]], dtype=torch.long, device=self.device)
            for index, layer in enumerate(self.layers):
                hidden, state.layers[index], _, _ = self._layer(
                    layer, hidden, positions, state.next_position + 1, past=state.layers[index],
                )
            logits = self.model.lm_head(self.backbone.norm(hidden)).float()
        state.next_position += 1
        return logits
