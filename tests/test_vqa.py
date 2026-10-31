import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from joint_pruning.vqa import load_evaluator, load_processor, official_predictions, evaluate


class VQATests(unittest.TestCase):
    def test_publisher_leave_one_out_formula(self):
        _, evaluator, _ = load_evaluator()
        for matches, expected in ((0, 0), (1, 30), (2, 60), (3, 90), (4, 100), (10, 100)):
            with self.subTest(matches=matches):
                annotation = {"question_id": 1, "question_type": "what", "answer_type": "other",
                              "answers": [{"answer_id": i + 1, "answer": "blue" if i < matches else "red"}
                                          for i in range(10)]}
                gt = SimpleNamespace(qa={1: copy.deepcopy(annotation)}, getQuesIds=lambda: [1])
                result = SimpleNamespace(qa={1: {"answer": "blue"}})
                metric = evaluator(gt, result)
                metric.evaluate([1])
                self.assertEqual(metric.accuracy["overall"], expected)

    def test_raw_predictions_are_not_extracted_from_reference(self):
        raw = "There are two sheep under the tree."
        self.assertEqual(official_predictions([{"question_id": 1, "text": raw}], [1]),
                         [{"question_id": 1, "answer": raw}])

    def test_publisher_normalization(self):
        processor, _ = load_processor()
        for raw, expected in (("No", "no"), ("TWO.", "2"), ("The coat is blue.", "coat is blue")):
            self.assertEqual(processor(raw), expected)

    def test_incomplete_duplicate_or_boolean_predictions_rejected(self):
        for rows, ids in (([{"question_id": 1, "text": "a"}], [1, 2]),
                          ([{"question_id": 1, "text": "a"}] * 2, [1]),
                          ([{"question_id": True, "text": "a"}], [1])):
            with self.assertRaises(ValueError):
                official_predictions(rows, ids)

    def test_official_file_pipeline_and_annotation_id_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qp, ap, pp = root / "q.json", root / "a.json", root / "predictions.jsonl"
            metadata = {"info": {}, "license": {}, "data_subtype": "val2014",
                        "data_type": "mscoco", "task_type": "Open-Ended"}
            qp.write_text(json.dumps({**metadata, "questions": [
                {"question_id": 1, "image_id": 7, "question": "What color?"}]}))
            annotation = {"question_id": 1, "image_id": 7, "answer_type": "other", "question_type": "what color",
                          "answers": [{"answer_id": i + 1, "answer": "blue"} for i in range(10)]}
            ap.write_text(json.dumps({**metadata, "annotations": [annotation]}))
            pp.write_text(json.dumps({"question_id": 1, "text": "BLUE."}) + "\n")
            result = evaluate(pp, qp, ap, root / "valid")
            self.assertEqual(result["accuracy"]["overall"], 100)
            self.assertEqual(json.loads((root / "valid/predictions.raw.json").read_text())[0]["answer"], "BLUE.")
            for answer in annotation["answers"]:
                answer.pop("answer_id")
            ap.write_text(json.dumps({**metadata, "annotations": [annotation]}))
            with self.assertRaises(ValueError):
                evaluate(pp, qp, ap, root / "invalid")
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
