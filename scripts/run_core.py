"""Phase 2: four-pass core matrix, same protocol across paired training seeds.

The primary comparison is SpinLoop (I, R, R2, R3) against the constant rotation
(I, R, R, R) at depth 4; both see the same data order, the same sampled depths and the
same parameter count. LoRA scaled by the pass index and a Spin arm trained without
feedback separate "rotation helps" from "any depth-scaled adapter helps".
"""
import argparse
import json
import time
from pathlib import Path

from common import (GSM8K, MODEL_06, RUNS, arm_lr, compare, comparison_summary, evaluate,
                    groups_summary, seed_dirs, train)

ARMS = {
    "single-spin": ["--rotate-first", "--min-depth", "1", "--max-depth", "1", "--mode", "spin"],
    "loop-lora": ["--mode", "lora", "--min-depth", "2", "--max-depth", "4"],
    "spin": ["--mode", "spin", "--min-depth", "2", "--max-depth", "4"],
    "fixed": ["--mode", "fixed-spin", "--min-depth", "2", "--max-depth", "4"],
    "no-feedback": ["--mode", "spin", "--alpha", "0", "--min-depth", "2", "--max-depth", "4"],
}
MATRIX = (
    ("original-d1", 1, None),
    ("no-rotation-d2", 2, None),
    ("single-spin-d1", 1, "single-spin"),
    ("spin-d2", 2, "spin"),
    ("spin-d3", 3, "spin"),
    ("spin-d4", 4, "spin"),
    ("fixed-d2", 2, "fixed"),
    ("fixed-d3", 3, "fixed"),
    ("fixed-d4", 4, "fixed"),
    ("loop-lora-d4", 4, "loop-lora"),
    ("no-feedback-d4", 4, "no-feedback"),
)
PAIRS = (
    ("fixed-d4", "spin-d4"),
    ("loop-lora-d4", "spin-d4"),
    ("no-feedback-d4", "spin-d4"),
    ("original-d1", "spin-d4"),
    ("single-spin-d1", "spin-d4"),
    ("original-d1", "spin-d2"),
    ("no-rotation-d2", "spin-d2"),
)


def run_seed(root, args, seed):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, extra in ARMS.items():
        started = time.time()
        train(GSM8K / "train.jsonl", root / name, model=args.model, extra=extra,
              lr=arm_lr(name, args.lr, args.lora_lr), seed=seed, batch_size=args.batch_size,
              microbatch=args.microbatch, log=root / "train.log")
        print(f"[seed {seed}] trained {name} in {time.time() - started:.0f}s", flush=True)
    for label, depth, adapter in MATRIX:
        evaluate(GSM8K / "dev.jsonl", root / label, model=args.model, depth=depth,
                 adapter=(root / adapter) if adapter else None, limit=args.limit_dev,
                 batch=args.eval_batch, max_new=args.max_new, log=root / "eval.log")
    for left, right in PAIRS:
        compare(root / left / "predictions.jsonl", root / right / "predictions.jsonl",
                root / f"compare-{right}-vs-{left}.json", log=root / "compare.log")
    result = {"seed": seed, "lr": args.lr, "lora_lr": args.lora_lr or args.lr,
              "limit_dev": args.limit_dev,
              "groups": groups_summary(root, [label for label, _, _ in MATRIX]),
              "comparisons": comparison_summary(root)}
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def pool(core_root):
    """Pair every finished seed per question, so intervals reflect question sampling only."""
    core_root = Path(core_root)
    seeds = seed_dirs(core_root)
    if not seeds:
        return None
    for left, right in PAIRS:
        compare([path / left / "predictions.jsonl" for path in seeds],
                [path / right / "predictions.jsonl" for path in seeds],
                core_root / "pooled" / f"compare-{right}-vs-{left}.json",
                log=core_root / "compare.log", force=True)
    result = {"seeds": [path.name for path in seeds],
              "comparisons": comparison_summary(core_root / "pooled")}
    (core_root / "pooled.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUNS / "core"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-lr", type=float, help="Defaults to --lr; set it when the pilot picked another")
    parser.add_argument("--model", default=str(MODEL_06))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--limit-dev", type=int, default=256)
    parser.add_argument("--max-new", type=int, default=256)
    args = parser.parse_args()

    for seed in args.seeds:
        result = run_seed(Path(args.out) / f"seed-{seed}", args, seed)
        print(json.dumps(result["comparisons"], indent=2), flush=True)
    pooled = pool(args.out)
    print(json.dumps(pooled, indent=2), flush=True)
    print("CORE_DONE", flush=True)


if __name__ == "__main__":
    main()
