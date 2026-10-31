"""Publisher VQAv2 scoring, adapted from this project's earlier verified wrapper.

Reuse the pinned evaluator and AgilePruner's submission answer processor.
Only Python 2 print syntax and indentation are converted, in memory.
"""
from __future__ import annotations

from collections import Counter
import csv
import importlib.util
import hashlib
import json
from pathlib import Path

from .data import sha256, write_json, validate_vqa_annotation

ROOT = Path(__file__).resolve().parents[1]


def verified_source(relative: str) -> tuple[Path, dict]:
    manifest = json.loads((ROOT / "upstream_sources.json").read_text(encoding="utf-8"))
    matches = [s for s in manifest["sources"] if s.get("vendored_path") == relative]
    if len(matches) != 1:
        raise ValueError(f"Missing/ambiguous pinned source: {relative}")
    source = matches[0]
    path = ROOT / relative
    if sha256(path) != source["sha256"]:
        raise ValueError(f"Pinned source changed: {relative}")
    return path, source


def load_evaluator():
    try:
        from lib2to3.refactor import RefactoringTool
    except ImportError as error:
        raise RuntimeError("The legacy official evaluator requires Python 3.10–3.12 (lib2to3)") from error
    converter = RefactoringTool(["lib2to3.fixes.fix_print"])
    classes, sources = [], []
    for relative, name in (("third_party/vqa/PythonHelperTools/vqaTools/vqa.py", "VQA"),
                           ("third_party/vqa/PythonEvaluationTools/vqaEvaluation/vqaEval.py", "VQAEval")):
        path, source = verified_source(relative)
        text = path.read_text(encoding="utf-8")
        converted = str(converter.refactor_string(text, str(path))).expandtabs(8)
        namespace = {"__name__": f"pinned_{name}", "__file__": str(path)}
        exec(compile(converted, str(path), "exec"), namespace)
        classes.append(namespace[name])
        sources.append({**source, "converted_sha256": hashlib.sha256(converted.encode("utf-8")).hexdigest()})
    return *classes, {"files": sources, "conversion": "fix_print + expandtabs(8); original bytes retained"}


def load_processor():
    path, source = verified_source("third_party/agilepruner/llava/eval/m4c_evaluator.py")
    spec = importlib.util.spec_from_file_location("pinned_submission_processor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EvalAIAnswerProcessor(), source


def official_predictions(rows, expected_ids):
    if (not expected_ids or any(type(qid) is not int or qid < 0 for qid in expected_ids)
            or len(expected_ids) != len(set(expected_ids))):
        raise ValueError("Official question IDs must be unique nonnegative integers")
    predictions, seen = [], set()
    for row in rows:
        qid, answer = row.get("question_id"), row.get("text")
        if type(qid) is not int or qid < 0 or qid in seen or not isinstance(answer, str):
            raise ValueError("Invalid or duplicate prediction")
        seen.add(qid)
        predictions.append({"question_id": qid, "answer": answer})
    if seen != set(expected_ids):
        raise ValueError("Prediction IDs must match the selected question set exactly")
    return predictions


def evaluate(predictions_path: Path, questions_path: Path, annotations_path: Path, output_dir: Path) -> dict:
    questions = json.loads(questions_path.read_text(encoding="utf-8-sig"))
    annotations = json.loads(annotations_path.read_text(encoding="utf-8-sig"))
    rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    expected = [q["question_id"] for q in questions["questions"]]
    submission = official_predictions(rows, expected)
    gt_by_id = {a["question_id"]: a for a in annotations["annotations"]}
    if len(gt_by_id) != len(annotations["annotations"]) or set(gt_by_id) != set(expected):
        raise ValueError("Question/annotation ID sets must be identical and unique")
    for q in questions["questions"]:
        a = gt_by_id[q["question_id"]]
        if a.get("image_id") != q.get("image_id") or len(a["answers"]) != 10:
            raise ValueError("Each question requires matching image_id and exactly ten references")
        validate_vqa_annotation(a)
    VQA, VQAEval, source = load_evaluator()
    processor, processor_source = load_processor()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "predictions.raw.json", submission)
    raw = {r["question_id"]: r["answer"] for r in submission}
    normalized = [{"question_id": r["question_id"], "answer": processor(r["answer"])} for r in submission]
    normalized_path = output_dir / "predictions.official.json"
    write_json(normalized_path, normalized)
    gt = VQA(str(annotations_path), str(questions_path))
    metric = VQAEval(gt, gt.loadRes(str(normalized_path), str(questions_path)), n=2)
    metric.evaluate(expected)
    report = {"protocol": "official VQA VQAEval + AgilePruner submission normalization", "unit": "percent",
              "question_count": len(expected), "accuracy": metric.accuracy, "per_question": metric.evalQA,
              "answer_type_counts": dict(Counter(a["answer_type"] for a in gt_by_id.values())),
              "source": source, "submission_processor": processor_source,
              "inputs": [{"path": str(p.resolve()), "sha256": sha256(p)}
                         for p in (predictions_path, questions_path, annotations_path)],
              "scope": "exact supplied question set; a subset is not a full benchmark reproduction"}
    write_json(output_dir / "official_scores.json", report)
    with (output_dir / "per_question.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["question_id", "raw_prediction", "normalized_prediction", "score_percent"])
        for row in normalized:
            qid = row["question_id"]
            writer.writerow([qid, raw[qid], row["answer"], metric.evalQA[qid]])
    return report
