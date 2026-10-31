import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_suite', ROOT / 'run_suite.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class SuiteTests(unittest.TestCase):
    def scoring_fixture(self, root):
        questions = {'info': {}, 'license': {}, 'data_subtype': 'val2014', 'data_type': 'mscoco',
                     'task_type': 'Open-Ended', 'questions': [
                         {'question_id': i, 'image_id': i, 'question': 'How many?'} for i in (1, 2)]}
        annotations = {**questions, 'annotations': [
            {'question_id': i, 'image_id': i, 'answer_type': 'number', 'question_type': 'how many',
             'answers': [{'answer_id': j, 'answer': '2'} for j in range(1, 11)]} for i in (1, 2)]}
        qp, ap, rp = root / 'q.json', root / 'a.json', root / 'r.jsonl'
        qp.write_text(json.dumps(questions))
        ap.write_text(json.dumps(annotations))
        records = [{**q, 'image': f'COCO_val2014_{q["image_id"]:012d}.jpg'} for q in questions['questions']]
        rp.write_text('\n'.join(json.dumps(row) for row in records))
        return qp, ap, rp

    def test_scoring_preflight_rejects_question_and_reference_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qp, ap, rp = self.scoring_fixture(root)
            suite.validate_scoring_inputs(rp, qp, ap)
            original = rp.read_text()
            for key, value in [('question', 'Different?'), ('image_id', 7), ('answers', [])]:
                rows = [json.loads(line) for line in original.splitlines()]
                rows[0][key] = value
                rp.write_text('\n'.join(json.dumps(row) for row in rows))
                with self.assertRaises(ValueError):
                    suite.validate_scoring_inputs(rp, qp, ap)

    def test_real_official_scoring_feeds_paired_quality_and_detects_changed_predictions(self):
        from joint_pruning.vqa import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qp, ap, _ = self.scoring_fixture(root)
            for name, answers in [('baseline', ['2', '3']), ('full', ['3', '2'])]:
                directory = root / name
                directory.mkdir()
                path = directory / 'answers_agile_format.jsonl'
                path.write_text('\n'.join(json.dumps({'question_id': i, 'text': answer})
                                          for i, answer in enumerate(answers, 1)))
                evaluate(path, qp, ap, directory / 'score')
            report = suite.paired_quality(root, 'baseline', 'full', ap)
            self.assertEqual(report['overall'], {'count': 2, 'mean_delta_points': 0,
                                                  'wins': 1, 'ties': 0, 'losses': 1})
            self.assertEqual(report['by_answer_type']['number'], report['overall'])
            (root / 'full/answers_agile_format.jsonl').write_text('changed')
            with self.assertRaises(ValueError):
                suite.paired_quality(root, 'baseline', 'full', ap)

    def flags(self, root):
        for directory in ('model', 'vision', 'images'):
            (root / directory).mkdir()
        (root / 'questions.jsonl').write_text('{}')
        return ['--model-path', str(root / 'model'), '--vision-path', str(root / 'vision'),
                '--questions', str(root / 'questions.jsonl'), '--images', str(root / 'images'),
                '--output-dir', str(root / 'output')]

    def test_partial_scoring_arguments_fail_before_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                suite.main(self.flags(root) + ['--annotations', 'unused'])
            self.assertFalse((root / 'output').exists())

    def test_child_failure_stops_suite_and_preserves_failed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(suite.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, ['fake'])) as run:
                self.assertEqual(suite.main(self.flags(root)), 1)
                self.assertEqual(run.call_count, 1)
            manifest = json.loads((root / 'output' / 'suite.json').read_text())
            self.assertEqual(manifest['status'], 'failed')
            self.assertEqual(manifest['active_step'], 'baseline')

    def test_success_runs_four_methods_and_four_comparisons_serially(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def child(command, **kwargs):
                if 'run' in command:
                    output = Path(command[command.index('--output-dir') + 1])
                    output.mkdir()
                    (output / 'summary.json').write_text(json.dumps({'completed': 1}))
                return subprocess.CompletedProcess(command, 0)
            with patch.object(suite.subprocess, 'run', side_effect=child) as run:
                self.assertEqual(suite.main(self.flags(root)), 0)
                self.assertEqual(run.call_count, 8)
                commands = [item.args[0] for item in run.call_args_list]
                self.assertEqual([c[c.index('--method')+1] for c in commands[:4]], ['agile64', 'joint', 'joint', 'joint'])
            self.assertEqual(json.loads((root / 'output' / 'suite.json').read_text())['status'], 'finished')


if __name__ == '__main__':
    unittest.main()
