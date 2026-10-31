import json
from pathlib import Path
import tempfile
import unittest

from joint_pruning.data import load_records, resolve_image, prepare_vqav2


class DataTests(unittest.TestCase):
    def test_legacy_question_key_is_preserved_as_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(json.dumps({"question_id": 1, "text": "How many?", "image": "1.jpg"}))
            self.assertEqual(load_records(path)[0]["question"], "How many?")

    def test_duplicate_or_boolean_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.jsonl"
            row = {"question_id": 1, "question": "?", "image": "a.jpg"}
            path.write_text("\n".join([json.dumps(row)] * 2))
            with self.assertRaises(ValueError):
                load_records(path)
            row["question_id"] = True
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                load_records(path)

    def test_image_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                resolve_image(Path(tmp), "../outside.jpg")

    def test_vqa_split_retains_official_records_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions = {"data_subtype": "val2014", "questions": [
                {"question_id": i, "image_id": i, "question": str(i)} for i in range(8)]}
            annotations = {"annotations": [
                {"question_id": i, "image_id": i, "answers": [{"answer_id": j + 1, "answer": "yes"} for j in range(10)],
                 "answer_type": "yes/no", "question_type": "is"} for i in range(8)]}
            qp, ap = root / "q.json", root / "a.json"
            qp.write_text(json.dumps(questions))
            ap.write_text(json.dumps(annotations))
            for name in ("first", "second"):
                prepare_vqav2(qp, ap, root / name, debug_count=2, validation_count=3, seed=7)
            first = root / "first"
            debug = load_records(first / "debug.jsonl")
            valid = load_records(first / "validation.jsonl")
            self.assertFalse({x["question_id"] for x in debug} & {x["question_id"] for x in valid})
            self.assertEqual((first / "validation.jsonl").read_bytes(),
                             (root / "second" / "validation.jsonl").read_bytes())
            self.assertEqual(len(valid[0]["answers"]), 10)
            self.assertTrue(valid[0]["image"].startswith("COCO_val2014_"))
            subset = json.loads((first / "validation.annotations.json").read_text())
            self.assertEqual(len(subset["annotations"]), 3)

    def test_vqa_mismatched_image_identity_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qp, ap = root / "q.json", root / "a.json"
            qp.write_text(json.dumps({"data_subtype": "val2014", "questions": [
                {"question_id": 1, "image_id": 1, "question": "?"}]}))
            ap.write_text(json.dumps({"annotations": [
                {"question_id": 1, "image_id": 2, "answers": []}]}))
            with self.assertRaises(ValueError):
                prepare_vqav2(qp, ap, root / "out", debug_count=0, validation_count=1)
            self.assertFalse((root / "out").exists())

    def test_repeated_answer_ids_rejected_before_subset_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qp, ap = root / "q.json", root / "a.json"
            qp.write_text(json.dumps({"data_subtype": "val2014", "questions": [
                {"question_id": 1, "image_id": 1, "question": "?"}]}))
            ap.write_text(json.dumps({"annotations": [
                {"question_id": 1, "image_id": 1, "answers": [{"answer_id": 1, "answer": "yes"}] * 10}]}))
            with self.assertRaises(ValueError):
                prepare_vqav2(qp, ap, root / "out", debug_count=0, validation_count=1)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
