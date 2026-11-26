"""Phase 1: two-pass pilot on Qwen3-0.6B, five groups, one learning rate per run.

Group A (original backbone) and B (frozen two-pass recurrence) need no training; C, D
and E share the data, the 430,080-parameter budget and the sample order, and differ only
in what adapts the second pass. Run it once per learning rate; the second run can reuse
the untrained groups of the first with ``--skip-baselines``.
"""
import argparse
import json
import time
from pathlib import Path

from common import GSM8K, MODEL_06, RUNS, compare, comparison_summary, evaluate, groups_summary, train

ARMS = {
    "single-spin": ["--rotate-first", "--min-depth", "1", "--max-depth", "1", "--mode", "spin"],
    "loop-lora": ["--mode", "lora", "--min-depth", "2", "--max-depth", "2"],
    "spin": ["--mode", "spin", "--min-depth", "2", "--max-depth", "2"],
}
BASELINES = ("original-d1", "no-rotation-d2")
EVALS = (
    ("original-d1", 1, None),
    ("no-rotation-d2", 2, None),
    ("single-spin-d1", 1, "single-spin"),
    ("loop-lora-d2", 2, "loop-lora"),
    ("spin-d2", 2, "spin"),
)
PAIRS = (
    ("original-d1", "spin-d2"),
    ("no-rotation-d2", "spin-d2"),
    ("single-spin-d1", "spin-d2"),
    ("loop-lora-d2", "spin-d2"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUNS / "pilot" / "seed-2026"))
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit-dev", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Do not re-evaluate the two untrained groups")
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    for name, extra in ARMS.items():
        started = time.time()
        train(GSM8K / "pilot.jsonl", root / name, model=MODEL_06, extra=extra, lr=args.lr,
              seed=args.seed, log=root / "train.log")
        print(f"trained {name} lr={args.lr} in {time.time() - started:.0f}s", flush=True)

    evals = [row for row in EVALS if not (args.skip_baselines and row[0] in BASELINES)]
    for label, depth, adapter in evals:
        evaluate(GSM8K / "dev.jsonl", root / label, model=MODEL_06, depth=depth,
                 adapter=(root / adapter) if adapter else None, limit=args.limit_dev,
                 batch=args.batch, max_new=args.max_new, log=root / "eval.log")

    evaluated = {label for label, _, _ in evals}
    for left, right in PAIRS:
        if left in evaluated and right in evaluated:
            compare(root / left / "predictions.jsonl", root / right / "predictions.jsonl",
                    root / f"compare-{right}-vs-{left}.json", log=root / "compare.log")

    result = {"lr": args.lr, "seed": args.seed, "limit_dev": args.limit_dev,
              "groups": groups_summary(root, [label for label, _, _ in EVALS]),
              "comparisons": comparison_summary(root)}
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
