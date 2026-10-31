from argparse import Namespace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from joint_pruning.experiment import run_experiment, compare_runs


class FakeRuntime:
    def __init__(self, *args, **kwargs):
        pass

    def metadata(self):
        return {'test_double': True, 'execution_path': 'prellm', 'position_policy': 'compact'}

    def run(self, image_path, question, config, **kwargs):
        selected = list(range(config.k))
        n, original = 64, 68
        length = original - n + config.k
        kept = [0] + [1 + i for i in selected] + [65, 66, 67]
        depth = config.auxiliary_depth if kwargs['method'] == 'joint' and config.needs_auxiliary else 0
        return {'prediction': 'yes', 'selected_indices': selected,
            'visual_count': n, 'grid_shape': [8, 8], 'diagnostics': {},
            'prompt': question + kwargs['prompt_suffix'], 'generated_tokens': 1,
            'generated_token_ids': [42], 'execution_path': 'prellm',
            'timings_ms': {'end_to_end': 1.0, 'ttft': 0.5}, 'position_policy': 'compact',
            'input_audit': {'question_positions': [65, 66], 'visual_positions': list(range(1, 65)),
                'question_token_ids': [10, 11], 'original_prompt_length': original,
                'main_input_length': length, 'main_position_ids': list(range(length)),
                'kept_sequence_positions': kept, 'prefill_cache_lengths': [length] * 2,
                'final_cache_lengths': [length] * 2, 'prune_layer': 0, 'auxiliary_depth': depth},
            'main_input_audit': {'initial_past_is_none': True, 'auxiliary_cache_reused': False,
                'input_state_source': 'original_projected_visual_and_original_text_embeddings',
                'main_prune_layer': 0, 'auxiliary_depth': depth, 'main_input_tokens': length,
                'compact_position_ids': list(range(length)),
                'position_ids_by_forward': [list(range(length))], 'forward_input_lengths': [length],
                'prefill_cache_lengths': [length] * 2, 'final_cache_lengths': [length] * 2,
                'original_selected_visual_indices': selected, 'original_kept_sequence_positions': kept}}


class ExperimentTests(unittest.TestCase):
    def setup_files(self, root, name='zero', method='joint', lambda_q=0, mu=0):
        for directory in ('images', 'model', 'vision'):
            (root / directory).mkdir(exist_ok=True)
        (root / 'images' / 'ok.jpg').write_bytes(b'test-double-image')
        config = root / (name + '.json')
        config.write_text(json.dumps({'k': 64, 'lambda_q': lambda_q, 'mu': mu}), encoding='utf-8')
        questions = root / 'questions.jsonl'
        questions.write_text(json.dumps({'question_id': 1, 'text': 'A?', 'image': 'ok.jpg'}), encoding='utf-8')
        return Namespace(config=config, questions=questions, images=root / 'images', output_dir=root / name,
            model_path=root / 'model', vision_path=root / 'vision', device='cpu', method=method,
            max_new_tokens=8, prompt_suffix=' short', warmup=0, seed=0,
            execution='prellm', selector_backend='global')

    def pair(self, root, kind='residual'):
        specifications = {'zero': [('baseline', 'agile64', 0, 0), ('zero', 'joint', 0, 0)],
            'question': [('zero', 'joint', 0, 0), ('question', 'joint', .25, 0)],
            'residual': [('question', 'joint', .25, 0), ('full', 'joint', .25, .25)]}
        paths = []
        for name, method, q, mu in specifications[kind]:
            args = self.setup_files(root, name, method, q, mu)
            self.assertEqual(run_experiment(args, runtime_factory=FakeRuntime), 0)
            paths.append(args.output_dir)
        return paths

    def test_success_records_v3_and_backend_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_files(Path(tmp))
            self.assertEqual(run_experiment(args, runtime_factory=FakeRuntime), 0)
            manifest = json.loads((args.output_dir / 'run.json').read_text())
            self.assertEqual((manifest['protocol_version'], manifest['execution'], manifest['selector_backend']),
                             (3, 'prellm', 'global'))
            self.assertEqual(manifest['status'], 'finished')
            with self.assertRaises(FileExistsError):
                run_experiment(args, runtime_factory=FakeRuntime)

    def test_rejects_legacy_and_unknown_backend_before_output(self):
        for execution, backend in [('layerwise', 'global'), ('prellm', 'numpy')]:
            with tempfile.TemporaryDirectory() as tmp:
                args = self.setup_files(Path(tmp))
                args.execution, args.selector_backend = execution, backend
                with self.assertRaises(ValueError):
                    run_experiment(args, runtime_factory=FakeRuntime)
                self.assertFalse(args.output_dir.exists())

    def test_missing_image_is_failed_and_next_question_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_files(Path(tmp))
            with args.questions.open('a') as stream:
                for qid, image in [(2, 'missing.jpg'), (3, 'ok.jpg')]:
                    stream.write('\n' + json.dumps({'question_id': qid, 'question': 'B?', 'image': image}))
            self.assertEqual(run_experiment(args, runtime_factory=FakeRuntime), 1)
            summary = json.loads((args.output_dir / 'summary.json').read_text())
            self.assertEqual((summary['completed'], summary['failed']), (2, 1))

    def test_model_failure_preserves_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_files(Path(tmp))
            def broken(*a, **kw):
                raise ValueError('weights missing')
            self.assertEqual(run_experiment(args, runtime_factory=broken), 1)
            self.assertEqual(json.loads((args.output_dir / 'run.json').read_text())['status'], 'failed')

    def test_invalid_main_cache_is_rejected_before_saving_prediction(self):
        class BadRuntime(FakeRuntime):
            def run(self, *args, **kwargs):
                result = super().run(*args, **kwargs)
                result['main_input_audit']['initial_past_is_none'] = False
                return result
        with tempfile.TemporaryDirectory() as tmp:
            args = self.setup_files(Path(tmp))
            self.assertEqual(run_experiment(args, runtime_factory=BadRuntime), 1)
            self.assertEqual((args.output_dir / 'results.jsonl').read_text(), '')

    def test_all_controlled_comparisons_pass(self):
        for kind in ('zero', 'question', 'residual'):
            with tempfile.TemporaryDirectory() as tmp:
                paths = self.pair(Path(tmp), kind)
                self.assertEqual(compare_runs(*paths, kind=kind)['count'], 1)

    def test_zero_requires_identical_ids_even_when_text_same(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.pair(Path(tmp), 'zero')
            result_path = paths[1] / 'results.jsonl'
            result = json.loads(result_path.read_text())
            result['generated_token_ids'] = [43]
            result_path.write_text(json.dumps(result) + '\n')
            with self.assertRaisesRegex(ValueError, 'zero'):
                compare_runs(*paths, kind='zero')

    def test_ablation_rejects_other_config_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.pair(Path(tmp))
            path = paths[1] / 'run.json'
            manifest = json.loads(path.read_text())
            manifest['config']['region_radius'] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                compare_runs(*paths, kind='residual')

    def test_rejects_corrupted_protocol_and_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.pair(Path(tmp))
            path = paths[1] / 'run.json'
            original = json.loads(path.read_text())
            for field, value in [('protocol_version', 2), ('source_sha256', {}), ('runtime', {}),
                                 ('status', 'finished_with_errors'), ('question_ids', [2])]:
                bad = copy.deepcopy(original)
                bad[field] = value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    compare_runs(*paths, kind='methods')

    def test_rejects_corrupted_main_audits_even_when_both_agree(self):
        cases = [('initial_past_is_none', False), ('auxiliary_cache_reused', True),
                 ('input_state_source', 'auxiliary_hidden'), ('main_prune_layer', 2),
                 ('prefill_cache_lengths', [576, 68]), ('final_cache_lengths', [69, 69]),
                 ('original_kept_sequence_positions', list(range(67))),
                 ('position_ids_by_forward', [[5]]), ('forward_input_lengths', [67])]
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.pair(Path(tmp))
            originals = [json.loads((p / 'results.jsonl').read_text()) for p in paths]
            for field, value in cases:
                with self.subTest(field=field):
                    for path, original in zip(paths, originals):
                        bad = copy.deepcopy(original)
                        bad['main_input_audit'][field] = value
                        (path / 'results.jsonl').write_text(json.dumps(bad) + '\n')
                    with self.assertRaises(ValueError):
                        compare_runs(*paths, kind='methods')

    def test_cli_defaults_and_rejects_layerwise(self):
        from joint_pruning.cli import main
        flags = ['run']
        for name in ('model-path', 'vision-path', 'questions', 'images', 'config', 'output-dir'):
            flags.extend(['--' + name, 'unused'])
        with patch('joint_pruning.experiment.run_experiment', return_value=0) as run:
            self.assertEqual(main(flags), 0)
            self.assertEqual(run.call_args.args[0].selector_backend, 'global')
            with self.assertRaises(SystemExit):
                main(flags + ['--execution', 'layerwise'])


if __name__ == '__main__':
    unittest.main()
