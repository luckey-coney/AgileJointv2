"""Run four controlled local-model experiments serially; never download anything."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from joint_pruning.data import write_json, load_records, _by_id, validate_vqa_annotation, sha256

ROOT = Path(__file__).resolve().parent


def validate_scoring_inputs(records_path, questions_path, annotations_path):
    """Reject a mismatched scoring set before spending GPU time."""
    records = load_records(records_path)
    questions = _by_id(json.loads(questions_path.read_text(encoding='utf-8-sig'))['questions'], 'question')
    annotations = _by_id(json.loads(annotations_path.read_text(encoding='utf-8-sig'))['annotations'], 'annotation')
    if set(questions) != set(annotations) or set(questions) != {r['question_id'] for r in records}:
        raise ValueError('JSONL and official scoring files must contain exactly the same question IDs')
    for row in records:
        q, a = questions[row['question_id']], annotations[row['question_id']]
        validate_vqa_annotation(a)
        image_id = row.get('image_id')
        if image_id is None:
            # The prepared VQAv2 manifests use COCO_val2014_000000xxxxxx.jpg.
            name = Path(row['image']).name
            if name.startswith('COCO_val2014_') and name.endswith('.jpg'):
                image_id = int(name[len('COCO_val2014_'):-4])
        if row['question'] != q['question'] or image_id != q['image_id'] or q['image_id'] != a['image_id']:
            raise ValueError(f'Question text/image identity differs from official scoring files: {row["question_id"]}')
        if row.get('answers') is not None and row['answers'] != a['answers']:
            raise ValueError(f'Reference answers differ from official scoring files: {row["question_id"]}')


def paired_quality(output_dir, left, right, annotations_path):
    """Summarize existing official per-question scores; no proxy metric."""
    reports = [json.loads((output_dir / name / 'score/official_scores.json').read_text(encoding='utf-8'))
               for name in (left, right)]
    for key in ('source', 'submission_processor', 'protocol', 'unit'):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f'Official score protocol differs: {key}')
    if reports[0]['inputs'][1:] != reports[1]['inputs'][1:]:
        raise ValueError('Official score question/annotation inputs differ')
    annotations = json.loads(annotations_path.read_text(encoding='utf-8-sig'))['annotations']
    types = {str(a['question_id']): a['answer_type'] for a in annotations}
    scores = [report['per_question'] for report in reports]
    if any(set(score) != set(types) for score in scores):
        raise ValueError('Official score question IDs differ')
    for name, report in zip((left, right), reports):
        if sha256(output_dir / name / 'answers_agile_format.jsonl') != report['inputs'][0]['sha256']:
            raise ValueError('Scored predictions changed')
    pairs = [{'question_id': int(qid), 'answer_type': types[qid], 'left_score': scores[0][qid],
              'right_score': scores[1][qid], 'delta': scores[1][qid] - scores[0][qid]} for qid in types]
    def aggregate(rows):
        return {'count': len(rows), 'mean_delta_points': sum(r['delta'] for r in rows) / len(rows),
                'wins': sum(r['delta'] > 0 for r in rows), 'ties': sum(r['delta'] == 0 for r in rows),
                'losses': sum(r['delta'] < 0 for r in rows)}
    return {'left': left, 'right': right, 'unit': 'percentage points', 'overall': aggregate(pairs),
            'by_answer_type': {kind: aggregate([r for r in pairs if r['answer_type'] == kind])
                               for kind in sorted(set(types.values()))}, 'pairs': pairs,
            'scope': 'Descriptive paired scores only; no statistical significance or generalization claim.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description='串行运行 Agile64、零权重控制、问题优先、完整剩余需求四组')
    for name in ('model-path', 'vision-path', 'questions', 'images', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--prompt-suffix', default='Answer the question using a single word or phrase.')
    parser.add_argument('--official-questions', type=Path, help='与 JSONL 完全同题的官方问题子集 JSON')
    parser.add_argument('--annotations', type=Path, help='与 JSONL 完全同题的官方十答案标注子集 JSON')
    args = parser.parse_args(argv)
    if bool(args.official_questions) != bool(args.annotations):
        parser.error('--official-questions 和 --annotations 必须同时提供')
    if args.max_new_tokens < 1 or args.warmup < 0 or args.seed < 0:
        parser.error('要求 max-new-tokens > 0、warmup >= 0、seed >= 0')
    for name in ('model_path', 'vision_path', 'images'):
        path = getattr(args, name).resolve()
        if not path.is_dir():
            parser.error(f'本地目录不存在：{path}')
        setattr(args, name, path)
    for name in ('questions', 'official_questions', 'annotations'):
        path = getattr(args, name)
        if path is not None:
            path = path.resolve()
            if not path.is_file():
                parser.error(f'本地文件不存在：{path}')
            setattr(args, name, path)
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        parser.error(f'拒绝覆盖已有目录：{args.output_dir}')
    if args.official_questions:
        try:
            validate_scoring_inputs(args.questions, args.official_questions, args.annotations)
        except (ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    groups = [('baseline', 'agile64', 'zero_k64.json'), ('zero', 'joint', 'zero_k64.json'),
              ('question', 'joint', 'question_k64.json'), ('full', 'joint', 'full_k64.json')]
    for _, _, filename in groups:
        if not (ROOT / 'configs' / filename).is_file():
            parser.error(f'缺少配置：configs/{filename}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logs = args.output_dir / 'logs'
    logs.mkdir()
    comparisons = args.output_dir / 'comparisons'
    comparisons.mkdir()
    manifest = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'protocol': 'agile_jointv2_controlled_suite_v1', 'commands': [], 'completed_steps': [],
                'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                'timing_note': 'Serial fixed order, one measured pass; repeat with balanced order before speed claims.'}
    manifest_path = args.output_dir / 'suite.json'

    def invoke(label, options):
        command = [sys.executable, '-m', 'joint_pruning', *map(str, options)]
        manifest['active_step'] = label
        manifest['commands'].append(command)
        write_json(manifest_path, manifest)
        print(f'运行 {label}；日志：{logs / (label + ".log")}', flush=True)
        with (logs / (label + '.log')).open('x', encoding='utf-8') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest['completed_steps'].append(label)
        write_json(manifest_path, manifest)

    try:
        for name, method, filename in groups:
            invoke(name, ['run', '--method', method, '--config', ROOT / 'configs' / filename,
                '--model-path', args.model_path, '--vision-path', args.vision_path,
                '--questions', args.questions, '--images', args.images,
                '--output-dir', args.output_dir / name, '--device', args.device,
                '--max-new-tokens', args.max_new_tokens, '--warmup', args.warmup, '--seed', args.seed,
                '--prompt-suffix', args.prompt_suffix])
        for kind, left, right in [('zero', 'baseline', 'zero'), ('question', 'zero', 'question'),
                                  ('residual', 'question', 'full'), ('methods', 'baseline', 'full')]:
            invoke('compare_' + kind, ['compare', '--kind', kind, '--left', args.output_dir / left,
                '--right', args.output_dir / right, '--output', comparisons / (kind + '.json')])
        if args.official_questions:
            for name, _, _ in groups:
                invoke('score_' + name, ['score-vqav2', '--predictions', args.output_dir / name / 'answers_agile_format.jsonl',
                    '--questions', args.official_questions, '--annotations', args.annotations,
                    '--output-dir', args.output_dir / name / 'score'])
            for left, right in [('baseline', 'question'), ('baseline', 'full'), ('question', 'full')]:
                write_json(comparisons / f'quality_{left}_{right}.json',
                           paired_quality(args.output_dir, left, right, args.annotations))
        summary = {}
        for name, _, _ in groups:
            value = json.loads((args.output_dir / name / 'summary.json').read_text(encoding='utf-8'))
            score = args.output_dir / name / 'score' / 'official_scores.json'
            if score.exists():
                value['official_accuracy'] = json.loads(score.read_text(encoding='utf-8'))['accuracy']
            summary[name] = value
        write_json(args.output_dir / 'summary.json', summary)
        manifest.update(status='finished', active_step=None)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        manifest.update(status='failed', error=str(error))
        print(f'实验组停止：{error}；查看 {logs}', file=sys.stderr)
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
    return 0 if manifest['status'] == 'finished' else 1


if __name__ == '__main__':
    raise SystemExit(main())
