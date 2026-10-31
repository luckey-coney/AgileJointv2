"""Auxiliary question scoring, original-token selection, fresh native generation.

The auxiliary shares frozen backbone weights but returns only question scores.
Its hidden states and KV never become inputs to the main generation pass.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from .runtime import Runtime


def auxiliary_question_relevance(decoder, inputs, visual_positions, question_positions, depth):
    """Run depth-1 full auxiliary layers, then only the final layer's LN/Q/K/RoPE."""
    torch = decoder.torch
    if inputs.ndim != 3 or inputs.shape[0] != 1:
        raise ValueError("Auxiliary inputs must have shape [1, sequence, hidden]")
    length = inputs.shape[1]
    if type(depth) is not int or not 1 <= depth <= len(decoder.layers):
        raise ValueError("Auxiliary depth must identify an existing 1-based decoder layer")
    decoder._indices("visual_positions", visual_positions, length)
    decoder._indices("question_positions", question_positions, length)
    if set(visual_positions) & set(question_positions):
        raise ValueError("Question and visual positions overlap")
    with torch.inference_mode():
        hidden = inputs
        positions = torch.arange(length, device=inputs.device, dtype=torch.long).unsqueeze(0)
        for layer in decoder.layers[:depth - 1]:
            hidden, cache, _, _ = decoder._layer(layer, hidden, positions, length)
            del cache
        layer = decoder.layers[depth - 1]
        attention = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        q = attention.q_proj(normalized).view(1, length, attention.num_heads, attention.head_dim).transpose(1, 2)
        k = attention.k_proj(normalized).view(1, length, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        cos, sin = attention.rotary_emb(k, seq_len=length)
        q, k = decoder.apply_rotary(q, k, cos, sin, positions)
        k = decoder.repeat_kv(k, attention.num_key_value_groups)
        return decoder._question_relevance(q, k, question_positions, visual_positions)


def gather_original_inputs(inputs, visual_positions, selected_indices):
    """Keep all text and selected ORIGINAL visual embeddings, in original order."""
    import torch
    from .decoder import LayerwiseDecoder
    if inputs.ndim != 3 or inputs.shape[0] != 1:
        raise ValueError("Main inputs must have shape [1, sequence, hidden]")
    length = inputs.shape[1]
    LayerwiseDecoder._indices("visual_positions", visual_positions, length)
    LayerwiseDecoder._indices("selected_indices", selected_indices, len(visual_positions), allow_empty=True)
    all_visual = set(visual_positions)
    selected_visual = {visual_positions[i] for i in selected_indices}
    kept = [i for i in range(length) if i not in all_visual or i in selected_visual]
    if not kept:
        raise ValueError("At least one text token must remain")
    indices = inputs.new_tensor(kept, dtype=torch.long)
    return inputs.index_select(1, indices), kept


def _cache_lengths(cache):
    if cache is None:
        raise ValueError("Native generation did not return its requested KV cache")
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    return [int(layer[0].shape[-2]) for layer in cache]


class PreLLMRuntime(Runtime):
    """Reused loader/auxiliary/main pass with the global v2 selector."""

    def metadata(self):
        return {**super().metadata(), "runner": "agile_jointv2_prellm_native_eager_common",
                "execution_path": "prellm", "position_policy": "compact",
                "main_attention": "native_eager", "auxiliary_cache_policy": "auxiliary_no_cache_reuse",
                "auxiliary_architecture": "shared_frozen_weights_full_prefix_then_qk_only",
                "auxiliary_depth_source": "config.auxiliary_depth",
                "main_prune_layer": 0,
                "timing_policy": "synchronized wall time including auxiliary, selection, transfers and native generation"}

    def _generate_main(self, inputs, max_new_tokens):
        """Bypass LLaVA's image wrapper, not native Transformers generation."""
        from transformers.generation.utils import GenerationMixin
        torch = self.torch
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        self.synchronize()
        started = time.perf_counter()
        forwards, durations, cache_lengths = [], [], []
        forward_started = None

        def before_forward(model, args, kwargs):
            nonlocal forward_started
            self.synchronize()
            forward_started = time.perf_counter()
            embeddings, ids = kwargs.get("inputs_embeds"), kwargs.get("input_ids")
            sequence = embeddings if embeddings is not None else ids
            positions = kwargs.get("position_ids")
            if sequence is None or positions is None:
                raise ValueError("Native main forward must expose its input and compact positions")
            if kwargs.get("images") is not None:
                raise ValueError("Main generation must not invoke image encoding again")
            past_is_none = kwargs.get("past_key_values") is None
            if not forwards and not past_is_none:
                raise ValueError("Main generation must start without auxiliary KV")
            forwards.append({"input_length": int(sequence.shape[1]),
                             "position_ids": positions[0].detach().cpu().tolist(),
                             "past_is_none": past_is_none})

        def after_forward(model, args, output):
            self.synchronize()
            durations.append((time.perf_counter() - forward_started) * 1000)
            cache_lengths.append(_cache_lengths(output.past_key_values))

        class TokenRecorder:
            def __init__(self):
                self.initial = True
                self.ids = []
                self.first_time = None

            def put(recorder, value):
                # GenerationMixin first streams its synthetic input_ids/BOS.
                if recorder.initial:
                    recorder.initial = False
                    return
                tokens = value.reshape(-1).tolist()
                if len(tokens) != 1:
                    raise ValueError("Only greedy batch-one token streaming is supported")
                self.synchronize()
                if recorder.first_time is None:
                    recorder.first_time = time.perf_counter()
                recorder.ids.extend(int(token) for token in tokens)

            def end(recorder):
                pass

        recorder = TokenRecorder()
        pre_handle = self.model.register_forward_pre_hook(before_forward, with_kwargs=True)
        post_handle = self.model.register_forward_hook(after_forward)
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, (list, tuple)) else eos
        if pad is None:
            pad = self.tokenizer.bos_token_id
        try:
            with torch.inference_mode():
                output = GenerationMixin.generate(
                    self.model, inputs_embeds=inputs,
                    attention_mask=torch.ones(inputs.shape[:2], device=inputs.device, dtype=torch.long),
                    # Let native prepare_inputs_for_generation derive positions
                    # from the growing mask. A fixed position_ids argument would
                    # otherwise be reused incorrectly on subsequent decode calls.
                    do_sample=False, num_beams=1, num_return_sequences=1,
                    max_new_tokens=max_new_tokens, use_cache=True,
                    eos_token_id=eos, pad_token_id=pad,
                    return_dict_in_generate=True, output_scores=False, streamer=recorder)
            self.synchronize()
            finished = time.perf_counter()
        finally:
            pre_handle.remove()
            post_handle.remove()
        ids = recorder.ids
        if not ids or len(ids) != len(forwards):
            raise ValueError("Native greedy generation token/forward counts do not match")
        if output.sequences[0, -len(ids):].detach().cpu().tolist() != ids:
            raise ValueError("Streamed token IDs differ from native generated sequences")
        expected = list(range(inputs.shape[1]))
        if forwards[0]["position_ids"] != expected:
            raise ValueError("Native prefill did not use compact positions")
        for step, record in enumerate(forwards[1:]):
            if record["position_ids"] != [inputs.shape[1] + step]:
                raise ValueError("Native decode did not advance compact positions")
        audit = {"initial_past_is_none": forwards[0]["past_is_none"],
                 "compact_position_ids": forwards[0]["position_ids"],
                 "position_ids_by_forward": [item["position_ids"] for item in forwards],
                 "forward_input_lengths": [item["input_length"] for item in forwards],
                 "prefill_cache_lengths": cache_lengths[0], "final_cache_lengths": cache_lengths[-1],
                 "main_input_tokens": int(inputs.shape[1]), "auxiliary_cache_reused": False,
                 "cache_length_note": "Observed final forward cache; last emitted token has not been forwarded."}
        return {"generated_token_ids": ids, "main_input_audit": audit,
                "timings_ms": {"prefill": durations[0], "native_decode_forward": sum(durations[1:]),
                               "decode": (finished - recorder.first_time) * 1000,
                               "native_generation": (finished - started) * 1000,
                               "main_ttft": (recorder.first_time - started) * 1000}}

    def run(self, image_path, question, config, max_new_tokens=64,
            prompt_suffix="Answer the question using a single word or phrase.", method="joint",
            selector_backend="global"):
        from PIL import Image
        from llava.mm_utils import process_images
        from dataclasses import replace
        from .global_selection import select_global_tokens
        torch = self.torch
        if method not in {"joint", "agile64"}:
            raise ValueError("method must be joint or agile64")
        if selector_backend != "global":
            raise ValueError("agile_jointv2 requires selector_backend=global")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if method == "agile64" and config.k != 64:
            raise ValueError("agile64 requires K=64")
        use_auxiliary = method == "joint" and config.needs_auxiliary
        self.synchronize()
        started = stage = time.perf_counter()
        timings = {}
        prompt, ids, query_tokens, slot = self._prompt(question, prompt_suffix)
        with Image.open(Path(image_path)) as image_file:
            image = image_file.convert("RGB")
        original_size = list(image.size)
        pixels = process_images([image], self.image_processor, self.model.config)
        if not torch.is_tensor(pixels) or pixels.ndim != 4 or pixels.shape[0] != 1:
            raise ValueError("Image preprocessing must produce one [1,C,H,W] grid")
        pixels = pixels.to(device=self.device, dtype=self.dtype)
        self.synchronize()
        timings["preprocessing"] = (time.perf_counter() - stage) * 1000
        tower = self.model.get_vision_tower()
        with torch.inference_mode():
            stage = time.perf_counter()
            features, cls_attention = tower(pixels)
            raw_salience = cls_attention.mean(dim=1).squeeze(0)
            self.synchronize()
            timings["vision"] = (time.perf_counter() - stage) * 1000
            stage = time.perf_counter()
            projected = self.model.get_model().mm_projector(features)
            self.synchronize()
            timings["projector"] = (time.perf_counter() - stage) * 1000
            stage = time.perf_counter()
            n, patch = int(features.shape[1]), int(tower.config.patch_size)
            height, width = map(int, pixels.shape[-2:])
            grid_shape = (height // patch, width // patch)
            if height % patch or width % patch or n != 576 or grid_shape != (24, 24):
                raise ValueError("Runtime requires all 576 original LLaVA-1.5 CLIP-336 patches")
            if grid_shape != (config.grid_height, config.grid_width):
                raise ValueError("Configured grid must match the actual CLIP grid")
            if raw_salience.shape != (n,) or config.k > n:
                raise ValueError("Invalid CLIP salience shape or visual budget")
            tokens = torch.tensor(ids, device=self.device, dtype=torch.long)
            embed = self.model.get_model().embed_tokens
            inputs = torch.cat((embed(tokens[:slot]), projected[0], embed(tokens[slot + 1:])), 0).unsqueeze(0)
            visual_positions = list(range(slot, slot + n))
            question_positions = [i if i < slot else i + n - 1 for i in query_tokens]
            length = int(inputs.shape[1])
            if length > self.context_length or length - n + config.k + max_new_tokens > self.context_length:
                raise ValueError("Auxiliary or compact main sequence exceeds model context")
            self.synchronize()
            timings["text_input"] = (time.perf_counter() - stage) * 1000
            stage = time.perf_counter()
            raw_relevance = None
            if use_auxiliary:
                raw_relevance = auxiliary_question_relevance(
                    self.decoder, inputs, visual_positions, question_positions, config.prune_layer)
            self.synchronize()
            timings["auxiliary"] = (time.perf_counter() - stage) * 1000 if use_auxiliary else 0.0
            stage = time.perf_counter()
            selection_config = replace(config, lambda_q=0.0, mu=0.0) if method == "agile64" else config
            result = select_global_tokens(projected[0], features[0], raw_salience, raw_relevance, selection_config)
            selected, diagnostics = result.selected_indices, dict(result.diagnostics)
            diagnostics.update({"raw_cls_salience": raw_salience.float().cpu().tolist(),
                                "clip_select_layer": tower.select_layer,
                                "baseline_scope": "official selector in shared native pre-LLM runner"})
            if raw_relevance is not None:
                raw_q = raw_relevance.float().cpu().tolist()
                diagnostics["raw_question_visual_attention"] = [v if math.isfinite(v) else None for v in raw_q]
                diagnostics["question_visual_attention_mass"] = sum(raw_q) if all(math.isfinite(v) for v in raw_q) else None
            compressed, kept = gather_original_inputs(inputs, visual_positions, selected)
            self.synchronize()
            timings["selection"] = (time.perf_counter() - stage) * 1000
            diagnostics.update({"execution_path": "prellm", "main_prune_layer": 0,
                                "selector_backend": selector_backend,
                                "auxiliary_depth": config.prune_layer if use_auxiliary else 0,
                                "selected_state_source": "original_projected_embeddings"})
            main_started = time.perf_counter()
            generated = self._generate_main(compressed, max_new_tokens)
            timings.update(generated["timings_ms"])
            timings["ttft"] = (main_started - started) * 1000 + timings.pop("main_ttft")
        generated_ids = generated["generated_token_ids"]
        prediction = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        main_audit = generated["main_input_audit"]
        main_audit.update({"original_selected_visual_indices": selected, "original_kept_sequence_positions": kept,
                           "input_state_source": "original_projected_visual_and_original_text_embeddings",
                           "main_prune_layer": 0, "auxiliary_depth": config.prune_layer if use_auxiliary else 0})
        timings["end_to_end"] = (time.perf_counter() - started) * 1000
        return {"prediction": prediction, "selected_indices": selected, "visual_count": n,
                "grid_shape": list(grid_shape), "diagnostics": diagnostics,
                "prompt": prompt, "question": question, "prompt_suffix": prompt_suffix,
                "generated_tokens": len(generated_ids), "generated_token_ids": generated_ids,
                "timings_ms": timings, "position_policy": "compact", "execution_path": "prellm",
                "main_input_audit": main_audit,
                "input_audit": {"question_positions": question_positions, "visual_positions": visual_positions,
                                "question_token_ids": [ids[i] for i in query_tokens],
                                "question_query_text": self.tokenizer.decode([ids[i] for i in query_tokens]),
                                "question_boundary_policy": "exclude suffix and any end-boundary crossing token",
                                "original_prompt_length": length, "kept_sequence_positions": kept,
                                "main_input_length": main_audit["main_input_tokens"],
                                "main_position_ids": main_audit["compact_position_ids"],
                                "prefill_cache_lengths": main_audit["prefill_cache_lengths"],
                                "final_cache_lengths": main_audit["final_cache_lengths"],
                                "original_image_size": original_size, "method": method,
                                "prune_layer": 0, "auxiliary_depth": config.prune_layer if use_auxiliary else 0}}
