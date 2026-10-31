"""Offline original LLaVA-1.5 runtime; no model/data downloads or package installs.

CLIP, projector, conversation and baseline selection reuse the pinned AgilePruner
source. Joint selection gathers H_L in the same prefill via LayerwiseDecoder.
The baseline reuses the official selector with L=0 in this COMMON runner; it is
not a timing reproduction of AgilePruner's complete original inference pipeline.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time


def enforce_offline():
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"


def preflight_runtime() -> dict:
    """Validate lazy runtime imports before creating outputs or loading weights."""
    enforce_offline()
    requirements = {"torch": "torch", "transformers": "transformers", "numpy": "numpy",
                    "PIL": "Pillow", "accelerate": "accelerate", "sentencepiece": "sentencepiece",
                    "google.protobuf": "protobuf", "tokenizers": "tokenizers",
                    "safetensors": "safetensors", "huggingface_hub": "huggingface_hub"}
    missing = []
    for module, distribution in requirements.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            available = False
        if not available:
            missing.append(distribution)
    if missing:
        raise RuntimeError("Missing runtime dependencies: " + ", ".join(missing) + "; no packages were installed")
    version = importlib.metadata.version("transformers")
    if version != "4.37.2":
        raise RuntimeError(f"Requires transformers==4.37.2, found {version}; environment was not modified")
    try:
        for module in requirements:
            importlib.import_module(module)
        import torch
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel
        vendor = Path(__file__).resolve().parents[1] / "third_party" / "agilepruner"
        existing = sys.modules.get("llava")
        if existing is not None and vendor not in Path(existing.__file__).resolve().parents:
            raise RuntimeError("Another llava package is imported; use a fresh process")
        if not (vendor / "llava/model/language_model/llava_llama.py").is_file():
            raise RuntimeError("Pinned vendored LLaVA sources are missing")
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.conversation import conv_templates
        from .decoder import LayerwiseDecoder
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Runtime dependency import failed: {error}") from error
    return {"torch": torch, "AutoTokenizer": AutoTokenizer, "CLIPImageProcessor": CLIPImageProcessor,
            "CLIPVisionModel": CLIPVisionModel, "LlavaConfig": LlavaConfig,
            "LlavaLlamaForCausalLM": LlavaLlamaForCausalLM, "LayerwiseDecoder": LayerwiseDecoder}


def _weight_files(root: Path) -> list[Path]:
    # Match from_pretrained(use_safetensors=...) selection, including directories
    # containing both formats or a stale shard index beside a standalone file.
    for weight_name, index_name in (("model.safetensors", "model.safetensors.index.json"),
                                    ("pytorch_model.bin", "pytorch_model.bin.index.json")):
        standalone = root / weight_name
        if standalone.is_file():
            if standalone.stat().st_size == 0:
                raise ValueError(f"Empty local weight file: {standalone}")
            return [standalone]
        index = root / index_name
        if index.is_file():
            data = json.loads(index.read_text(encoding="utf-8"))
            shards = set(data.get("weight_map", {}).values())
            if not shards or any(not isinstance(part, str) for part in shards):
                raise ValueError(f"Invalid weight shard index: {index}")
            result = []
            for part in sorted(shards):
                file = (root / part).resolve()
                if root not in file.parents:
                    raise ValueError(f"Weight shard resolves outside model directory: {part}")
                if not file.is_file() or file.stat().st_size == 0:
                    raise ValueError(f"Missing or empty local weight shard: {file}")
                result.append(file)
            return result
    raise ValueError(f"No local weight files found in {root}")


def validate_local_paths(model_path, vision_path) -> tuple[Path, Path]:
    result = []
    for name, value in (("model", model_path), ("vision", vision_path)):
        path = Path(value).expanduser().resolve()
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError(f"{name}_path must be an existing local checkpoint directory with config.json: {path}")
        _weight_files(path)
        result.append(path)
    return tuple(result)


def checkpoint_fingerprint(path: Path) -> dict:
    """Hash the loaded local files once outside per-sample inference timing.

    This proves equality between paired runs, not the publisher's identity.
    """
    files = []
    for file in _weight_files(path):
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        files.append({"name": file.relative_to(path).as_posix(), "bytes": file.stat().st_size,
                      "sha256": digest.hexdigest()})
    auxiliary = {}
    for name in ("tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "preprocessor_config.json", "generation_config.json",
                 "model.safetensors.index.json", "pytorch_model.bin.index.json"):
        file = path / name
        if file.is_file():
            auxiliary[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return {"path": str(path), "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
            "weight_files": files, "auxiliary_sha256": auxiliary}


def validate_model_pair_config(model_config, vision_data: dict):
    """Structural compatibility only; no publisher identity claim is made."""
    vision = vision_data.get("vision_config", vision_data)
    if vision.get("model_type", "clip_vision_model") not in {"clip", "clip_vision_model"}:
        raise ValueError("Vision checkpoint must use the native CLIP architecture")
    if vision.get("hidden_size") != model_config.mm_hidden_size:
        raise ValueError("CLIP hidden_size differs from LLaVA mm_hidden_size")
    if vision.get("image_size") != 336 or vision.get("patch_size") != 14:
        raise ValueError("Original LLaVA-1.5 runtime requires CLIP image_size=336, patch_size=14")


def validate_loading_info(info: dict, component: str, allowed_unexpected=()) -> dict:
    """Reject missing learned tensors rather than using random initialization."""
    buffers = (".rotary_emb.inv_freq", ".rotary_emb.cos_cached", ".rotary_emb.sin_cached")
    missing = [k for k in info.get("missing_keys", []) if not k.endswith(buffers)]
    unexpected = [k for k in info.get("unexpected_keys", [])
                  if not k.endswith(buffers) and not k.startswith(allowed_unexpected)]
    mismatched, errors = info.get("mismatched_keys", []), info.get("error_msgs", [])
    if missing or unexpected or mismatched or errors:
        raise ValueError(f"Incomplete {component} checkpoint: missing={missing[:8]}, unexpected={unexpected[:8]}, "
                         f"mismatched={mismatched[:4]}, errors={errors}")
    return {"missing_keys": info.get("missing_keys", []),
            "allowed_unexpected_keys": info.get("unexpected_keys", []),
            "mismatched_keys": mismatched, "error_msgs": errors}


def _common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def question_token_span(full, before, through) -> range:
    """Keep only tokens provably in the original question, before any suffix.

    Slow SentencePiece lacks character offsets. Prefix agreement isolates stable
    question tokens; a token merging across the end boundary is excluded. A
    newline between question and suffix additionally separates their word tokens.
    Empty spans are rejected by the runtime, never replaced with suffix queries.
    """
    start, end = _common_prefix(full, before), _common_prefix(full, through)
    return range(start, end) if end > start else range(0)


class Runtime:
    """One resident original LLaVA-1.5 model, single image, greedy batch=1."""

    def __init__(self, model_path, vision_path, device="cuda:0"):
        # Validate actual local assets before Transformers can resolve identifiers.
        self.model_path, self.vision_path = validate_local_paths(model_path, vision_path)
        backend = preflight_runtime()
        torch = backend["torch"]
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only cpu/cuda devices are supported")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        config = backend["LlavaConfig"].from_pretrained(str(self.model_path), local_files_only=True)
        if not hasattr(config, "mm_hidden_size") or not hasattr(config, "mm_vision_tower"):
            raise ValueError("Use original LLaVA-1.5 weights, not a converted llava-hf checkpoint")
        if getattr(config, "s2", False) or getattr(config, "unfreeze_mm_vision_tower", False):
            raise ValueError("Only frozen, single-grid CLIP is supported")
        if getattr(config, "mm_vision_select_feature", "patch") != "patch":
            raise ValueError("Only patch-only CLIP features are supported")
        if getattr(config, "mm_patch_merge_type", "flat") != "flat":
            raise ValueError("Only flat single-image patch merging is supported")
        if getattr(config, "image_aspect_ratio", "square") not in {"square", "pad"}:
            raise ValueError("Only square/padded single-image preprocessing is supported")
        if config.pretraining_tp != 1 or config.rope_scaling is not None:
            raise ValueError("Only pretraining_tp=1, unscaled RoPE is supported")
        self.original_vision_identifier = config.mm_vision_tower
        validate_model_pair_config(config, json.loads((self.vision_path / "config.json").read_text(encoding="utf-8")))
        # Read complete fingerprints before loading, outside all per-sample timers.
        self.checkpoint_fingerprints = {"model": checkpoint_fingerprint(self.model_path),
                                        "vision": checkpoint_fingerprint(self.vision_path)}
        config.mm_vision_tower = str(self.vision_path)
        self.tokenizer = backend["AutoTokenizer"].from_pretrained(
            str(self.model_path), use_fast=False, local_files_only=True)
        use_safe = (self.model_path / "model.safetensors").exists() or (self.model_path / "model.safetensors.index.json").exists()
        self.model, info = backend["LlavaLlamaForCausalLM"].from_pretrained(
            str(self.model_path), config=config, local_files_only=True, torch_dtype=self.dtype,
            low_cpu_mem_usage=True, attn_implementation="eager", visual_token_num=576,
            output_loading_info=True, use_safetensors=use_safe)
        self.loading_info = {"language_projector": validate_loading_info(
            info, "language/projector", ("model.vision_tower.",))}
        self.model.to(device=self.device, dtype=self.dtype)
        tower = self.model.get_vision_tower()
        tower.image_processor = backend["CLIPImageProcessor"].from_pretrained(str(self.vision_path), local_files_only=True)
        vision_safe = (self.vision_path / "model.safetensors").exists() or (self.vision_path / "model.safetensors.index.json").exists()
        tower.vision_tower, info = backend["CLIPVisionModel"].from_pretrained(
            str(self.vision_path), local_files_only=True, torch_dtype=self.dtype,
            output_loading_info=True, use_safetensors=vision_safe)
        self.loading_info["vision"] = validate_loading_info(
            info, "vision", ("text_model.", "text_projection.", "visual_projection.", "logit_scale"))
        tower.is_loaded = True
        tower.to(device=self.device, dtype=self.dtype)
        self.image_processor = tower.image_processor
        self.model.eval().requires_grad_(False)
        self._check_special_tokens()
        self.decoder = backend["LayerwiseDecoder"](self.model)
        self.context_length = int(config.max_position_embeddings)

    def _check_special_tokens(self):
        from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        tokens = []
        if getattr(self.model.config, "mm_use_im_patch_token", True):
            tokens.append(DEFAULT_IMAGE_PATCH_TOKEN)
        if getattr(self.model.config, "mm_use_im_start_end", False):
            tokens.extend((DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN))
        self.tokenizer.add_tokens(tokens, special_tokens=True)
        if len(self.tokenizer) > self.model.get_input_embeddings().num_embeddings:
            raise ValueError("Tokenizer exceeds checkpoint embedding vocabulary; no new weights are initialized")

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def metadata(self) -> dict:
        return {**self.checkpoint_fingerprints,
                "weight_fingerprints_recorded": True, "publisher_identity_verified": False,
                "identity_scope": "SHA256 of every loaded local weight file and both configs; no comparison to publisher hashes",
                "loading_info": self.loading_info, "device": str(self.device), "dtype": str(self.dtype),
                "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy")},
                "original_vision_identifier": self.original_vision_identifier,
                "position_policy": "original_sparse", "runner": "layerwise_sdpa_common",
                "timing_policy": "synchronized single-run wall time; model loading excluded",
                "vision_feature_source": "native CLIP hidden_states[select_layer][:,1:]",
                "salience_source": "native CLIP attentions[select_layer][:,:,0,1:].mean(heads)",
                "clip_index_note": "native same tuple index preserved; hidden_states includes embeddings while attentions does not"}

    def _prompt(self, question, suffix):
        from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must contain original question text")
        if not isinstance(suffix, str):
            raise ValueError("prompt_suffix must be a separate string")
        if DEFAULT_IMAGE_TOKEN in question or DEFAULT_IMAGE_TOKEN in suffix:
            raise ValueError("Question/suffix must not contain an additional image placeholder")
        marker = DEFAULT_IMAGE_TOKEN
        if getattr(self.model.config, "mm_use_im_start_end", False):
            marker = DEFAULT_IM_START_TOKEN + marker + DEFAULT_IM_END_TOKEN
        user_message = marker + "\n" + question + ("\n" + suffix if suffix else "")
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], user_message)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        user_start = prompt.rfind(user_message)
        if user_start < 0:
            raise ValueError("Cannot map original question into native llava_v1 prompt")
        q_start = user_start + len(marker) + 1
        encode = lambda s: tokenizer_image_token(s, self.tokenizer, IMAGE_TOKEN_INDEX)
        ids = encode(prompt)
        question_tokens = list(question_token_span(ids, encode(prompt[:q_start]),
                                                   encode(prompt[:q_start + len(question)])))
        if not question_tokens:
            raise ValueError("No stable original-question tokens; refusing to use format instruction as query")
        slots = [i for i, token in enumerate(ids) if token == IMAGE_TOKEN_INDEX]
        if len(slots) != 1 or slots[0] in question_tokens:
            raise ValueError("Prompt must contain exactly one image placeholder outside the question")
        return prompt, ids, question_tokens, slots[0]

    def run(self, image_path, question, config, max_new_tokens=64,
            prompt_suffix="Answer the question using a single word or phrase.", method="joint") -> dict:
        from PIL import Image
        from llava.mm_utils import process_images
        from .selection import select_tokens
        torch = self.torch
        if method not in {"joint", "agile64"}:
            raise ValueError("method must be joint or agile64")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if method == "agile64" and config.k != 64:
            raise ValueError("agile64 requires K=64")
        self.synchronize()
        started = time.perf_counter()
        timings = {}
        stage = time.perf_counter()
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
            # Calling the tower directly preserves the complete original visual
            # candidates and obtains features/CLS salience from the SAME CLIP run.
            features, cls_attention = tower(pixels)
            raw_salience = cls_attention.mean(dim=1).squeeze(0)
            self.synchronize()
            timings["vision"] = (time.perf_counter() - stage) * 1000
            stage = time.perf_counter()
            projected = self.model.get_model().mm_projector(features)
            self.synchronize()
            timings["projector"] = (time.perf_counter() - stage) * 1000
            stage = time.perf_counter()
            n = int(features.shape[1])
            patch = int(tower.config.patch_size)
            height, width = map(int, pixels.shape[-2:])
            if height % patch or width % patch or n != (height // patch) * (width // patch):
                raise ValueError("CLIP feature rows do not match original patch-grid coordinates")
            grid_shape = (height // patch, width // patch)
            if n != 576 or grid_shape != (24, 24):
                raise ValueError("This first runtime supports original LLaVA-1.5 CLIP-336 with all 576 patches")
            if raw_salience.shape != (n,):
                raise ValueError("Unexpected CLIP CLS attention shape")
            if config.k > n:
                raise ValueError("K exceeds original visual token count")
            if method == "joint" and not 1 <= config.prune_layer <= len(self.decoder.layers):
                raise ValueError("Joint prune_layer must identify an existing 1-based decoder layer")
            tokens = torch.tensor(ids, device=self.device, dtype=torch.long)
            embed = self.model.get_model().embed_tokens
            inputs = torch.cat((embed(tokens[:slot]), projected[0], embed(tokens[slot + 1:])), 0).unsqueeze(0)
            visual_positions = list(range(slot, slot + n))
            question_positions = [i if i < slot else i + n - 1 for i in query_tokens]
            length = inputs.shape[1]
            if length + max_new_tokens > self.context_length:
                raise ValueError("Original prompt positions plus requested generation exceed model context")
            self.synchronize()
            timings["text_input"] = (time.perf_counter() - stage) * 1000
            diagnostics = {}

            def selection_callback(raw_relevance):
                nonlocal diagnostics
                if method == "agile64":
                    from llava.model.llava_arch import effective_rank, select_diverse_tokens_by_attention_and_distance
                    # effective_rank centers its FP32 argument in place. Clone so
                    # CPU reference execution cannot mutate the live projected H_0.
                    erank = effective_rank(projected[0].clone()).item()
                    normalized = projected / (projected.norm(dim=-1, keepdim=True) + 1e-8)
                    distances = 1.0 - normalized[0] @ normalized[0].T
                    selected = select_diverse_tokens_by_attention_and_distance(
                        raw_salience.unsqueeze(0), distances, erank, max_tokens=64, static_tau=None)
                    selected = sorted(selected.cpu().tolist())
                    diagnostics = {"selector": "official_agilepruner_adaptive64", "effective_rank": erank,
                                   "static_tau": None, "baseline_scope": "official selection in shared layerwise runner",
                                   "raw_cls_salience": raw_salience.float().cpu().tolist()}
                    return selected
                # One bulk device→CPU transfer for the entire joint selector.
                packed = torch.cat((features[0].float(), raw_salience.float()[:, None],
                                    raw_relevance.float()[:, None]), dim=1).cpu().numpy()
                raw_s, raw_q = packed[:, -2], packed[:, -1]
                mean = float(raw_s.mean())
                if not mean > 0 or not all(math.isfinite(float(value)) for value in raw_s):
                    raise ValueError("CLIP salience must be finite with a positive full-image mean")
                salience = raw_s / mean
                result = select_tokens(packed[:, :-2], salience, raw_q, grid_shape, config)
                diagnostics = dict(result.diagnostics)
                diagnostics.update({"raw_cls_salience": raw_s.tolist(), "salience_mean_one": salience.tolist(),
                                    "raw_question_visual_attention": [float(v) if math.isfinite(float(v)) else None for v in raw_q],
                                    "question_visual_attention_mass": float(raw_q.sum()) if all(math.isfinite(float(v)) for v in raw_q) else None,
                                    "salience_scale": "full-image mean=1", "group_features": "original CLIP features",
                                    "clip_select_layer": tower.select_layer})
                return result.selected_indices

            result = self.decoder.prefill(inputs, visual_positions, question_positions,
                                          config.prune_layer if method == "joint" else 0, selection_callback)
            timings.update(result.timings_ms)
            logits = result.logits
            generated = []
            eos = self.tokenizer.eos_token_id
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            first_token_time = None
            decode_started = None
            for step in range(max_new_tokens):
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Model returned nonfinite generation logits")
                token = logits[:, -1].argmax(-1, keepdim=True)
                token_id = int(token.item())
                generated.append(token_id)
                if first_token_time is None:
                    self.synchronize()
                    first_token_time = time.perf_counter()
                    decode_started = first_token_time
                if token_id in eos_ids or step + 1 == max_new_tokens:
                    break
                logits = self.decoder.decode(token, result.state)
            self.synchronize()
            finished = time.perf_counter()
        timings["ttft"] = (first_token_time - started) * 1000
        timings["decode"] = (finished - decode_started) * 1000
        prediction = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        timings["end_to_end"] = (time.perf_counter() - started) * 1000
        return {"prediction": prediction, "selected_indices": result.state.selected_indices,
                "visual_count": n, "grid_shape": list(grid_shape), "diagnostics": diagnostics,
                "prompt": prompt, "question": question, "prompt_suffix": prompt_suffix,
                "generated_tokens": len(generated), "generated_token_ids": generated,
                "timings_ms": timings, "position_policy": "original_sparse",
                "input_audit": {"question_positions": question_positions, "visual_positions": visual_positions,
                                "question_token_ids": [ids[i] for i in query_tokens],
                                "question_query_text": self.tokenizer.decode([ids[i] for i in query_tokens]),
                                "question_boundary_policy": "exclude suffix and any end-boundary crossing token",
                                "original_prompt_length": length, "kept_sequence_positions": result.state.kept_positions,
                                "prefill_cache_lengths": [length if i < (config.prune_layer if method == "joint" else 0)
                                                          else len(result.state.kept_positions) for i in range(len(self.decoder.layers))],
                                "final_cache_lengths": [int(c.key.shape[-2]) for c in result.state.layers],
                                "next_original_position": result.state.next_position,
                                "original_image_size": original_size, "method": method,
                                "prune_layer": config.prune_layer if method == "joint" else 0}}
