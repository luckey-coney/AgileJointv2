"""Local-only question manifests and deterministic VQAv2 subsets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_id(value) -> bool:
    return (type(value) is int and value >= 0) or (isinstance(value, str) and bool(value.strip()))


def load_records(path: Path) -> list[dict]:
    rows, seen = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object")
        qid = row.get("question_id")
        if not valid_id(qid) or qid in seen:
            raise ValueError(f"Line {line_number}: invalid/duplicate question_id {qid!r}")
        question = row.get("question", row.get("text"))
        if not isinstance(question, str) or not isinstance(row.get("image"), str) or not row["image"]:
            raise ValueError(f"Line {line_number}: question/text and image must be strings")
        if "question" in row and "text" in row and row["question"] != row["text"]:
            raise ValueError(f"Line {line_number}: conflicting question and text")
        rows.append({**row, "question": question})
        seen.add(qid)
    if not rows:
        raise ValueError("Question file is empty")
    return rows


def resolve_image(root: Path, relative: str) -> Path:
    root = root.resolve()
    if Path(relative).is_absolute():
        raise ValueError("Image must use a relative path inside the image directory")
    image = (root / relative).resolve()
    if not image.is_relative_to(root):
        raise ValueError(f"Image escapes image directory: {relative}")
    if not image.is_file():
        raise FileNotFoundError(image)
    return image


def _by_id(rows: list[dict], kind: str) -> dict:
    result = {}
    for row in rows:
        qid = row["question_id"]
        if type(qid) is not int or qid < 0 or qid in result:
            raise ValueError(f"Invalid or duplicate {kind} ID: {qid!r}")
        result[qid] = row
    return result


def validate_vqa_annotation(annotation: dict) -> None:
    """The publisher's leave-one-out scoring requires distinct annotator IDs."""
    answers = annotation.get("answers")
    if not isinstance(answers, list) or len(answers) != 10:
        raise ValueError("VQAv2 requires exactly ten answer records")
    ids = []
    for answer in answers:
        if (not isinstance(answer, dict) or type(answer.get("answer_id")) is not int
                or not isinstance(answer.get("answer"), str)):
            raise ValueError("Every VQAv2 reference requires integer answer_id and string answer")
        ids.append(answer["answer_id"])
    if sorted(ids) != list(range(1, 11)):
        raise ValueError("VQAv2 answer_id values must be unique and exactly 1 through 10")


def prepare_vqav2(questions_path: Path, annotations_path: Path, output_dir: Path, *,
                  debug_count: int = 10, validation_count: int = 50, seed: int = 0) -> dict:
    """Subset existing official files; never fetch questions, annotations or images.

    Split by image so questions about a shared image cannot leak between sets.
    The original annotations and file-level evaluation metadata are retained.
    """
    if type(debug_count) is not int or debug_count < 0 or type(validation_count) is not int or validation_count < 1:
        raise ValueError("debug_count >= 0 and validation_count >= 1 are required")
    questions = json.loads(questions_path.read_text(encoding="utf-8-sig"))
    annotations = json.loads(annotations_path.read_text(encoding="utf-8-sig"))
    subtype = questions.get("data_subtype", "val2014")
    if subtype != "val2014":
        raise ValueError("This annotated subset command supports VQAv2 val2014 only")
    qmap, amap = _by_id(questions["questions"], "question"), _by_id(annotations["annotations"], "annotation")
    if set(qmap) != set(amap):
        raise ValueError("Full question and annotation IDs differ")
    for qid, q in qmap.items():
        if type(q.get("image_id")) is not int or q["image_id"] < 0 or q["image_id"] != amap[qid].get("image_id"):
            raise ValueError(f"Question/annotation image identity mismatch: {qid}")
        validate_vqa_annotation(amap[qid])
    ids = sorted(qmap)
    random.Random(seed).shuffle(ids)
    debug_ids = ids[:debug_count]
    debug_images = {qmap[qid]["image_id"] for qid in debug_ids}
    valid_ids = [qid for qid in ids[debug_count:] if qmap[qid]["image_id"] not in debug_images][:validation_count]
    if len(debug_ids) != debug_count or len(valid_ids) != validation_count:
        raise ValueError("Insufficient questions after separating debug/validation image IDs")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, chosen in (("debug", debug_ids), ("validation", valid_ids)):
        rows = [{**qmap[qid], "image": f"COCO_{subtype}_{qmap[qid]['image_id']:012d}.jpg",
                 "answers": amap[qid]["answers"], "answer_type": amap[qid].get("answer_type")}
                for qid in chosen]
        (output_dir / f"{name}.jsonl").write_text("".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
        write_json(output_dir / f"{name}.questions.json", {**questions, "questions": [qmap[qid] for qid in chosen]})
        write_json(output_dir / f"{name}.annotations.json", {**annotations, "annotations": [amap[qid] for qid in chosen]})
    info = {"seed": seed, "debug_ids": debug_ids, "validation_ids": valid_ids,
            "debug_validation_images_disjoint": True, "data_subtype": subtype,
            "questions_sha256": sha256(questions_path), "annotations_sha256": sha256(annotations_path),
            "image_files_checked": False, "scope": "local subset preparation; no download or inference"}
    write_json(output_dir / "subset.json", info)
    return info
