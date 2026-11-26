"""Phase 3: controlled multi-hop lookup task — accuracy by hop count against model depth.

Training covers 1-4 hops; evaluation also covers 5-8 hops, so the grid separates
"more passes at a fixed difficulty" from "harder questions at a fixed budget". Rows are
stored sorted by hop count and answers are a single label, so full splits are evaluated
instead of a truncated prefix that would drop the hard hops.
"""
import argparse
import json
import time
from pathlib import Path

from common import (HOPS, MODEL_06, RUNS, arm_lr, compare, comparison_summary, evaluate,
                    groups_summary, read_json, train)

ARMS = {
    "single-spin": ["--rotate-first", "--min-depth", "1", "--max-depth", "1", "--mode", "spin"],
    "loop-lora": ["--mode", "lora", "--min-depth", "2", "--max-depth", "4"],
    "spin": ["--mode", "spin", "--min-depth", "2", "--max-depth", "4"],
    "fixed": ["--mode", "fixed-spin", "--min-depth", "2", "--max-depth", "4"],
}
MATRIX = (
    ("original-d1", 1, None),
    ("no-rotation-d2", 2, None),
    ("single-spin-d1", 1, "single-spin"),
    ("spin-d2", 2, "spin"),
    ("spin-d4", 4, "spin"),
    ("fixed-d4", 4, "fixed"),
    ("loop-lora-d4", 4, "loop-lora"),
)
PAIRS = (
    ("fixed-d4", "spin-d4"),
    ("no-rotation-d2", "spin-d2"),
    ("original-d1", "spin-d4"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUNS / "hops" / "seed-2026"))
    parser.add_argument("--model", default=str(MODEL_06))
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-lr", type=float, help="Defaults to --lr")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--max-new", type=int, default=12)
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    for name, extra in ARMS.items():
        started = time.time()
        train(HOPS / "train.jsonl", root / name, model=args.model, extra=extra,
              lr=arm_lr(name, args.lr, args.lora_lr), seed=args.seed, batch_size=args.batch_size,
              microbatch=args.microbatch, max_length=512, log=root / "train.log")
        print(f"[hops] trained {name} in {time.time() - started:.0f}s", flush=True)

    result = {"seed": args.seed, "lr": args.lr, "lora_lr": args.lora_lr or args.lr}
    for split in ("dev", "test"):
        for label, depth, adapter in MATRIX:
            evaluate(HOPS / f"{split}.jsonl", root / split / label, model=args.model, depth=depth,
                     adapter=(root / adapter) if adapter else None, batch=args.eval_batch,
                     max_new=args.max_new, log=root / f"eval-{split}.log")
        for left, right in PAIRS:
            compare(root / split / left / "predictions.jsonl", root / split / right / "predictions.jsonl",
                    root / split / f"compare-{right}-vs-{left}.json", log=root / "compare.log")
        result[split] = {
            "groups": groups_summary(root / split, [label for label, _, _ in MATRIX]),
            "accuracy_by_hop": {label: (read_json(root / split / label / "eval_summary.json") or {})
                                .get("accuracy_by_hop") for label, _, _ in MATRIX},
            "comparisons": comparison_summary(root / split),
        }
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print("HOPS_DONE", flush=True)


if __name__ == "__main__":
    main()
