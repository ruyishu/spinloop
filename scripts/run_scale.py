"""Phase 3: replicate the decisive cells on Qwen3-1.7B with a matched parameter budget.

At hidden width 2048 the rotation adapter holds 860,160 scalars, so the LoRA control uses
Q rank 3 and V rank 6 over the same 28 layers. Only the arms that decided the 0.6B story
are repeated here.
"""
import argparse
import json
import time
from pathlib import Path

from common import (GSM8K, MODEL_17, RUNS, arm_lr, compare, comparison_summary, evaluate,
                    groups_summary, train)

ARMS = {
    "single-spin": ["--rotate-first", "--min-depth", "1", "--max-depth", "1", "--mode", "spin"],
    "loop-lora": ["--mode", "lora", "--min-depth", "2", "--max-depth", "4"],
    "spin": ["--mode", "spin", "--min-depth", "2", "--max-depth", "4"],
    "fixed": ["--mode", "fixed-spin", "--min-depth", "2", "--max-depth", "4"],
}
MATRIX = (
    ("original-d1", 1, None),
    ("single-spin-d1", 1, "single-spin"),
    ("spin-d2", 2, "spin"),
    ("spin-d4", 4, "spin"),
    ("fixed-d4", 4, "fixed"),
    ("loop-lora-d4", 4, "loop-lora"),
)
PAIRS = (
    ("fixed-d4", "spin-d4"),
    ("loop-lora-d4", "spin-d4"),
    ("original-d1", "spin-d2"),
    ("original-d1", "spin-d4"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUNS / "scale-1.7b" / "seed-2026"))
    parser.add_argument("--model", default=str(MODEL_17))
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-lr", type=float, help="Defaults to --lr")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--limit-dev", type=int, default=256)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--no-checkpoint-passes", action="store_true")
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    for name, extra in ARMS.items():
        started = time.time()
        train(GSM8K / "train.jsonl", root / name, model=args.model, extra=extra,
              lr=arm_lr(name, args.lr, args.lora_lr), seed=args.seed, batch_size=args.batch_size,
              microbatch=args.microbatch, checkpoint_passes=not args.no_checkpoint_passes,
              log=root / "train.log")
        print(f"[1.7B] trained {name} in {time.time() - started:.0f}s", flush=True)
    for label, depth, adapter in MATRIX:
        evaluate(GSM8K / "dev.jsonl", root / label, model=args.model, depth=depth,
                 adapter=(root / adapter) if adapter else None, limit=args.limit_dev,
                 batch=args.eval_batch, max_new=args.max_new, log=root / "eval.log")
    for left, right in PAIRS:
        compare(root / left / "predictions.jsonl", root / right / "predictions.jsonl",
                root / f"compare-{right}-vs-{left}.json", log=root / "compare.log")

    result = {"seed": args.seed, "lr": args.lr, "lora_lr": args.lora_lr or args.lr,
              "limit_dev": args.limit_dev,
              "groups": groups_summary(root, [label for label, _, _ in MATRIX]),
              "comparisons": comparison_summary(root)}
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["comparisons"], indent=2), flush=True)
    print("SCALE_DONE", flush=True)


if __name__ == "__main__":
    main()
