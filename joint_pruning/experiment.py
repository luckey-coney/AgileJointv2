"""Auditable pre-LLM runs and controlled global-selection comparisons."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from .global_config import GlobalConfig
from .data import load_records, resolve_image, sha256, write_json


def source_fingerprints() -> dict:
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "joint_pruning").glob("*.py"))
    files += sorted((root / "third_party").rglob("*.py"))
    files += [root / "upstream_sources.json", root / "requirements.reference.txt", root / "run_suite.py"]
    return {path.relative_to(root).as_posix(): sha256(path) for path in files}


def distribution(values) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {"count": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "min": ordered[0], "max": ordered[-1]}


def summarize(results: list[dict], total: int, failed: int) -> dict:
    keys = sorted({key for r in results for key in r.get("timings_ms", {})})
    count = sum(r["visual_count"] for r in results)
    return {"total": total, "completed": len(results), "failed": failed,
            "unprocessed": total - len(results) - failed,
            "official_accuracy": None, "quality_note": "Use the official evaluator; no proxy score is reported here.",
            "selected_tokens": distribution([len(r["selected_indices"]) for r in results]),
            "weighted_retention_ratio": sum(len(r["selected_indices"]) for r in results) / count if count else None,
            "generated_tokens": distribution([r["generated_tokens"] for r in results]),
            "fallbacks": dict(Counter(reason for r in results for reason in
                                      (r.get("diagnostics", {}).get("fallback_reasons") or ["none"]))),
            "timings_ms": {key: distribution([r["timings_ms"][key] for r in results
                                               if r.get("timings_ms", {}).get(key) is not None]) for key in keys}}


def save_selection_svg(path: Path, record: dict) -> None:
    """Render original grid indices; never infer object identities from peaks."""
    shape = record.get("grid_shape")
    if not shape or len(shape) != 2 or shape[0] * shape[1] != record["visual_count"]:
        return
    rows, cols = shape
    chosen = set(record["selected_indices"])
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * 22}" height="{rows * 22 + 35}" viewBox="0 0 {cols * 22} {rows * 22 + 35}">',
                '<rect width="100%" height="100%" fill="white"/>',
                f'<text x="4" y="19" font-family="sans-serif" font-size="12">Selected {len(chosen)} / {rows * cols}</text>']
    for index in range(rows * cols):
        r, c = divmod(index, cols)
        color = "#126C91" if index in chosen else "#E6ECEF"
        elements.append(f'<rect x="{c * 22 + 1}" y="{r * 22 + 30}" width="20" height="20" fill="{color}"><title>Token {index}, row {r}, col {c}</title></rect>')
    path.write_text("\n".join(elements + ["</svg>"]), encoding="utf-8")


def run_experiment(args, runtime_factory=None) -> int:
    config = GlobalConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8-sig")))
    rows = load_records(args.questions)
    execution = getattr(args, "execution", "prellm")
    selector_backend = getattr(args, "selector_backend", "global")
    if execution != "prellm" or selector_backend != "global":
        raise ValueError("agile_jointv2 requires execution=prellm and selector_backend=global")
    if args.method not in ("joint", "agile64"):
        raise ValueError("method must be joint or agile64")
    if args.method == "agile64" and (config.k != 64 or config.needs_auxiliary):
        raise ValueError("agile64 requires K=64 and lambda_q=mu=0 (use zero_k64.json)")
    if args.max_new_tokens < 1 or args.warmup < 0 or args.seed < 0:
        raise ValueError("max_new_tokens > 0, warmup >= 0 and seed >= 0 are required")
    for path in (args.model_path, args.vision_path, args.images):
        if not path.is_dir():
            raise FileNotFoundError(f"Required local directory: {path}")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {args.output_dir}")
    builtin_runtime = runtime_factory is None
    if builtin_runtime:
        from .runtime import preflight_runtime
        from .prellm import PreLLMRuntime
        preflight_runtime()
        runtime_factory = PreLLMRuntime
    args.output_dir.mkdir(parents=True, exist_ok=False)
    details = args.output_dir / "samples"
    details.mkdir()
    manifest = {"status": "loading", "created_utc": datetime.now(timezone.utc).isoformat(),
                 "protocol_version": 3, "execution": execution,
                 "selector_backend": selector_backend,
                "method": args.method, "config": asdict(config), "questions_sha256": sha256(args.questions),
                "questions_path": str(args.questions.resolve()), "images_path": str(args.images.resolve()),
                "model_path": str(args.model_path.resolve()), "vision_path": str(args.vision_path.resolve()),
                "generation": {"max_new_tokens": args.max_new_tokens, "prompt_suffix": args.prompt_suffix,
                               "do_sample": False, "num_beams": 1, "seed": args.seed},
                "warmup": args.warmup, "source_sha256": source_fingerprints(),
                "question_ids": [r["question_id"] for r in rows],
                "timing_scope": "per-sample runtime; source/image hashing and report I/O excluded; selection and transfers included",
                "timing_limit": "One measured pass per sample; use repetitions and a quiet GPU before any speed claim.",
                "weight_identity_limit": "See runtime metadata; config hashes alone are not full checkpoint identity."}
    run_path = args.output_dir / "run.json"
    write_json(run_path, manifest)
    results, failed = [], 0
    options = {"max_new_tokens": args.max_new_tokens, "prompt_suffix": args.prompt_suffix, "method": args.method}
    if execution == "prellm":
        options["selector_backend"] = selector_backend
    try:
        if builtin_runtime:
            import torch
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)
        # Runtime imports are already validated. No inference occurs during metadata capture.
        runtime = runtime_factory(args.model_path, args.vision_path, device=args.device)
        manifest["runtime"] = runtime.metadata()
        for index in range(args.warmup):
            row = rows[index % len(rows)]
            runtime.run(resolve_image(args.images, row["image"]), row["question"], config, **options)
        manifest["status"] = "running"
        write_json(run_path, manifest)
        with (args.output_dir / "results.jsonl").open("x", encoding="utf-8") as out, \
             (args.output_dir / "answers_agile_format.jsonl").open("x", encoding="utf-8") as answers, \
             (args.output_dir / "errors.jsonl").open("x", encoding="utf-8") as errors:
            for index, row in enumerate(rows):
                try:
                    image_path = resolve_image(args.images, row["image"])
                    image_hash = sha256(image_path)
                    result = runtime.run(image_path, row["question"], config, **options)
                    selected = result["selected_indices"]
                    if (len(selected) != config.k or len(set(selected)) != len(selected)
                            or selected != sorted(selected)
                            or any(type(i) is not int or not 0 <= i < result["visual_count"] for i in selected)):
                        raise ValueError("Runtime violated the exact visual budget/original-index contract")
                    result.update(question_id=row["question_id"], question=row["question"], image=row["image"],
                                  image_sha256=image_hash, references=row.get("answers"),
                                  answer_type=row.get("answer_type"))
                    _validate_prellm_record(result, config.k)
                    _validate_auxiliary_depth(result, config, args.method)
                    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
                    write_json(details / f"{index:06d}.json", result)
                    save_selection_svg(details / f"{index:06d}.svg", result)
                    out.write(serialized + "\n")
                    answers.write(json.dumps({"question_id": row["question_id"], "text": result["prediction"]},
                                             ensure_ascii=False, allow_nan=False) + "\n")
                    out.flush()
                    answers.flush()
                    results.append(result)
                except Exception as error:
                    failed += 1
                    errors.write(json.dumps({"question_id": row["question_id"], "error": repr(error)},
                                            ensure_ascii=False) + "\n")
                    errors.flush()
                print(f"{index + 1}/{len(rows)} completed={len(results)} failed={failed}", flush=True)
        manifest["status"] = "finished" if not failed else "finished_with_errors"
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
    finally:
        summary = summarize(results, len(rows), failed)
        manifest.update(completed=len(results), failed=failed, unprocessed=summary["unprocessed"])
        write_json(args.output_dir / "summary.json", summary)
        write_json(run_path, manifest)
    return 0 if manifest["status"] == "finished" else 1


def _validate_prellm_record(record: dict, k: int) -> None:
    """Validate observed original and compact main inputs, not just declared K."""
    required = ("question_id", "question", "image_sha256", "prompt", "references",
                "visual_count", "selected_indices", "position_policy", "input_audit")
    if any(key not in record for key in required):
        raise ValueError("PreLLM result is missing required input/selection audit fields")
    n, selected = record["visual_count"], record["selected_indices"]
    if (type(n) is not int or n < 1 or not isinstance(selected, list)
            or len(selected) != k or any(type(i) is not int or not 0 <= i < n for i in selected)
            or selected != sorted(set(selected))):
        raise ValueError("PreLLM result violates actual K/original visual-index contract")
    audit = record["input_audit"]
    fields = ("question_positions", "visual_positions", "question_token_ids",
              "original_prompt_length", "main_input_length", "main_position_ids")
    if not isinstance(audit, dict) or any(key not in audit for key in fields):
        raise ValueError("PreLLM result is missing required input_audit fields")
    length, main_length = audit["original_prompt_length"], audit["main_input_length"]
    if (type(length) is not int or length < n or type(main_length) is not int
            or main_length < 1 or main_length != length - n + k):
        raise ValueError("PreLLM original/main input lengths do not match actual visual retention")
    for key in ("question_positions", "visual_positions"):
        indices = audit[key]
        if (not isinstance(indices, list) or not indices
                or any(type(i) is not int or not 0 <= i < length for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError(f"PreLLM invalid original input mapping: {key}")
    if (len(audit["visual_positions"]) != n
            or set(audit["question_positions"]) & set(audit["visual_positions"])):
        raise ValueError("PreLLM visual count or question/visual mapping is inconsistent")
    query_ids = audit["question_token_ids"]
    if (not isinstance(query_ids, list) or len(query_ids) != len(audit["question_positions"])
            or any(type(i) is not int or i < 0 for i in query_ids)):
        raise ValueError("PreLLM question token IDs do not match question positions")
    positions = audit["main_position_ids"]
    if (record["position_policy"] != "compact" or not isinstance(positions, list)
            or any(type(i) is not int for i in positions) or positions != list(range(main_length))):
        raise ValueError("PreLLM main generation must use observed compact positions")

    generated = record.get("generated_token_ids")
    if (not isinstance(generated, list) or not generated
            or any(type(i) is not int or i < 0 for i in generated)
            or type(record.get("generated_tokens")) is not int
            or record["generated_tokens"] != len(generated)):
        raise ValueError("PreLLM generated token IDs/count are missing or inconsistent")
    main = record.get("main_input_audit", {})
    if (record.get("execution_path") != "prellm"
            or main.get("initial_past_is_none") is not True
            or main.get("auxiliary_cache_reused") is not False
            or main.get("main_prune_layer") != 0
            or main.get("input_state_source") != "original_projected_visual_and_original_text_embeddings"):
        raise ValueError("PreLLM main pass must start with original embeddings and empty KV")
    kept_visual = {audit["visual_positions"][i] for i in selected}
    visual = set(audit["visual_positions"])
    kept = [i for i in range(length) if i not in visual or i in kept_visual]
    if (audit.get("kept_sequence_positions") != kept
            or main.get("original_kept_sequence_positions") != kept
            or main.get("original_selected_visual_indices") != selected
            or main.get("main_input_tokens") != main_length
            or main.get("compact_position_ids") != positions):
        raise ValueError("PreLLM original embedding gather mapping is inconsistent")
    expected_positions = [positions] + [[main_length + step] for step in range(len(generated) - 1)]
    if (main.get("position_ids_by_forward") != expected_positions
            or main.get("forward_input_lengths") != [main_length] + [1] * (len(generated) - 1)):
        raise ValueError("PreLLM native forward sequence/positions do not match generated tokens")
    prefill, final = main.get("prefill_cache_lengths"), main.get("final_cache_lengths")
    if (not isinstance(prefill, list) or not prefill or not isinstance(final, list)
            or len(final) != len(prefill)
            or any(type(v) is not int or v != main_length for v in prefill)
            or any(type(v) is not int or v != main_length + len(generated) - 1 for v in final)
            or audit.get("prefill_cache_lengths") != prefill or audit.get("final_cache_lengths") != final):
        raise ValueError("PreLLM all-layer observed KV lengths are inconsistent")


def _validate_auxiliary_depth(record, config, method):
    expected = config.auxiliary_depth if method == "joint" and config.needs_auxiliary else 0
    for name in ("input_audit", "main_input_audit"):
        if record[name].get("auxiliary_depth") != expected:
            raise ValueError("PreLLM auxiliary depth does not match active weights/method")


def compare_runs(left: Path, right: Path, *, kind: str = "methods") -> dict:
    if kind not in ("methods", "zero", "question", "residual"):
        raise ValueError("Unknown comparison kind")
    runs = [json.loads((p / "run.json").read_text(encoding="utf-8")) for p in (left, right)]
    for run in runs:
        if (run.get("execution"), run.get("protocol_version"), run.get("selector_backend")) != ("prellm", 3, "global"):
            raise ValueError("Comparison requires agile_jointv2 prellm protocol 3/global")
        if run.get("status") != "finished" or run.get("failed", 0) or run.get("unprocessed", 0):
            raise ValueError("Only complete runs with zero failed/unprocessed samples can be paired")
    for key in ("questions_sha256", "question_ids", "generation", "warmup", "model_path", "vision_path", "runtime", "source_sha256"):
        if any(key not in run for run in runs) or runs[0][key] != runs[1][key]:
            raise ValueError(f"Comparison protocol differs or is missing: {key}")
    configs = [GlobalConfig.from_dict(run["config"]) for run in runs]
    methods = [run["method"] for run in runs]
    if any(method not in ("joint", "agile64") for method in methods):
        raise ValueError("Unknown run method")
    for config, method in zip(configs, methods):
        if method == "agile64" and (config.k != 64 or config.needs_auxiliary):
            raise ValueError("Agile64 baseline requires zero weights and K64")
    allowed = {"methods": {"lambda_q", "mu"}, "zero": set(),
               "question": {"lambda_q"}, "residual": {"mu"}}[kind]
    for key, value in asdict(configs[0]).items():
        if key not in allowed and value != asdict(configs[1])[key]:
            raise ValueError(f"Comparison {kind} changed a controlled configuration: {key}")
    if kind == "zero" and (methods != ["agile64", "joint"] or any(c.needs_auxiliary for c in configs)):
        raise ValueError("zero requires official Agile64 versus zero-weight joint")
    if kind == "question" and (methods != ["joint", "joint"] or configs[0].lambda_q != 0
            or configs[1].lambda_q <= 0 or any(c.mu != 0 for c in configs)):
        raise ValueError("question requires zero weights versus positive lambda_q only")
    if kind == "residual" and (methods != ["joint", "joint"] or configs[0].mu != 0 or configs[1].mu <= 0):
        raise ValueError("residual requires mu=0 versus positive mu only")
    records = [[json.loads(line) for line in (p / "results.jsonl").read_text(encoding="utf-8").splitlines() if line]
               for p in (left, right)]
    for run, rows, config in zip(runs, records, configs):
        if not rows or [r["question_id"] for r in rows] != run["question_ids"] or run.get("completed") != len(rows):
            raise ValueError("Result IDs/order/count do not match the run manifest")
        for record in rows:
            _validate_prellm_record(record, config.k)
            _validate_auxiliary_depth(record, config, run["method"])
    pairs = []
    for a, b in zip(*records):
        for key in ("question_id", "question", "image_sha256", "prompt", "references", "visual_count"):
            if a[key] != b[key]:
                raise ValueError(f"Question {a['question_id']}: paired input differs: {key}")
        for key in ("question_positions", "visual_positions", "question_token_ids", "original_prompt_length",
                    "main_input_length", "main_position_ids"):
            if a["input_audit"][key] != b["input_audit"][key]:
                raise ValueError(f"Question {a['question_id']}: paired input mapping differs: {key}")
        same_ids = a["generated_token_ids"] == b["generated_token_ids"]
        same_selection = a["selected_indices"] == b["selected_indices"]
        same_prediction = a["prediction"] == b["prediction"]
        if kind == "zero" and not (same_ids and same_selection and same_prediction):
            raise ValueError(f"Question {a['question_id']}: zero-weight baseline equivalence failed")
        pairs.append({"question_id": a["question_id"], "left_prediction": a["prediction"],
            "right_prediction": b["prediction"], "same_prediction": same_prediction,
            "same_selection": same_selection, "same_generated_token_ids": same_ids,
            "selected_intersection": len(set(a["selected_indices"]) & set(b["selected_indices"])),
            "left_timings_ms": a["timings_ms"], "right_timings_ms": b["timings_ms"]})
    return {"count": len(pairs), "kind": kind, "execution": "prellm", "protocol_version": 3,
            "left": str(left.resolve()), "right": str(right.resolve()),
            "selection_changed": sum(not r["same_selection"] for r in pairs), "pairs": pairs,
            "official_accuracy": None, "scope": "paired outputs and timing observations; official scoring is separate"}
