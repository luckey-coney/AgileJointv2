"""Commands are local-only; help and configuration checks require no ML stack."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .global_config import GlobalConfig
from .data import prepare_vqav2, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="AgileJoint v2：全图竞争与剩余需求实验")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-config", help="只检查本地配置，不加载模型")
    inspect.add_argument("--config", type=Path, required=True)
    prepare = commands.add_parser("prepare-vqav2", help="从已有官方文件固定抽样，不下载")
    for flag in ("questions", "annotations", "output-dir"):
        prepare.add_argument("--" + flag, type=Path, required=True)
    prepare.add_argument("--debug-count", type=int, default=10)
    prepare.add_argument("--validation-count", type=int, default=50)
    prepare.add_argument("--seed", type=int, default=0)
    run = commands.add_parser("run", help="使用已有本地权重运行；必须先准备环境和数据")
    for flag in ("model-path", "vision-path", "questions", "images", "config", "output-dir"):
        run.add_argument("--" + flag, type=Path, required=True)
    run.add_argument("--method", choices=("joint", "agile64"), default="joint")
    run.add_argument("--execution", choices=("prellm",), default="prellm")
    run.add_argument("--selector-backend", choices=("global",), default="global")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--max-new-tokens", type=int, default=64)
    run.add_argument("--prompt-suffix", default="Answer the question using a single word or phrase.")
    run.add_argument("--warmup", type=int, default=3)
    run.add_argument("--seed", type=int, default=0)
    compare = commands.add_parser("compare", help="核对同题同条件结果及指定单变量控制")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--kind", choices=("methods", "zero", "question", "residual"), default="methods")
    score = commands.add_parser("score-vqav2", help="固定官方 VQA 评分器；只读取本地预测和标注")
    for flag in ("predictions", "questions", "annotations", "output-dir"):
        score.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect-config":
            print(json.dumps(asdict(GlobalConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8-sig")))), indent=2))
        elif args.command == "prepare-vqav2":
            prepare_vqav2(args.questions, args.annotations, args.output_dir, debug_count=args.debug_count,
                          validation_count=args.validation_count, seed=args.seed)
        elif args.command == "run":
            from .experiment import run_experiment
            return run_experiment(args)
        elif args.command == "compare":
            from .experiment import compare_runs
            if args.output.exists():
                raise FileExistsError(args.output)
            result = compare_runs(args.left, args.right, kind=args.kind)
            serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
        elif args.command == "score-vqav2":
            from .vqa import evaluate
            result = evaluate(args.predictions, args.questions, args.annotations, args.output_dir)
            print(json.dumps(result["accuracy"], ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(2, f"错误：{error}\n")
