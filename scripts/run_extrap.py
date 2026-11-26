"""Phase 3: held-out evaluation, extrapolation beyond the trained depth, and inference-time probes.

Only run after the configuration is frozen on the development split. The primary matrix
runs for every seed so the pooled interval can pair questions across seeds; extrapolation
and probes run for the first seed only, because they probe one checkpoint rather than
compare training runs. A positive delta always means the right-hand variant is better.
"""
import argparse
import json
from pathlib import Path

from common import GSM8K, MODEL_06, RUNS, compare, comparison_summary, evaluate, groups_summary, read_json

PRIMARY = (
    ("single-spin-d1", 1, "single-spin", ()),
    ("spin-d2", 2, "spin", ()),
    ("spin-d4", 4, "spin", ()),
    ("fixed-d4", 4, "fixed", ()),
    ("loop-lora-d4", 4, "loop-lora", ()),
)
SHARED = (("original-d1", 1, None, ()),)
EXTRAPOLATION = (
    ("spin-d6", 6, "spin", ()),
    ("clamped-d6", 6, "spin", ("--clamp", "4")),
    ("fixed-d6", 6, "fixed", ()),
    ("spin-d8", 8, "spin", ()),
    ("clamped-d8", 8, "spin", ("--clamp", "4")),
    ("fixed-d8", 8, "fixed", ()),
    ("constant-at-d4", 4, "spin", ("--constant",)),
    ("reversed-at-d4", 4, "spin", ("--reverse",)),
    ("nofeedback-at-d4", 4, "spin", ("--alpha", "0")),
)
POOLED = (
    ("fixed-d4", "spin-d4"),
    ("loop-lora-d4", "spin-d4"),
    ("single-spin-d1", "spin-d4"),
    ("original-d1", "spin-d4"),
    ("original-d1", "spin-d2"),
)
PROBES = (
    ("clamped-d6", "spin-d6"),
    ("clamped-d8", "spin-d8"),
    ("fixed-d6", "spin-d6"),
    ("fixed-d8", "spin-d8"),
    ("spin-d4", "spin-d6"),
    ("constant-at-d4", "spin-d4"),
    ("reversed-at-d4", "spin-d4"),
    ("nofeedback-at-d4", "spin-d4"),
)


def run_group(data, root, checkpoint, rows, args):
    for label, depth, adapter, flags in rows:
        evaluate(data, root / label, model=args.model, depth=depth,
                 adapter=(checkpoint / adapter) if adapter else None, flags=flags,
                 limit=args.limit, batch=args.batch, max_new=args.max_new, log=root / "eval.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="Trained seed directories; the first one also gets the extrapolation probes")
    parser.add_argument("--data", default=str(GSM8K / "test.jsonl"))
    parser.add_argument("--out", default=str(RUNS / "test"))
    parser.add_argument("--model", default=str(MODEL_06))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--primary-only", action="store_true", help="Skip extrapolation and probes")
    args = parser.parse_args()

    root = Path(args.out)
    checkpoints = [Path(path) for path in args.checkpoints]
    run_group(args.data, root / "shared", checkpoints[0], SHARED, args)
    for index, checkpoint in enumerate(checkpoints):
        seed_root = root / checkpoint.name
        run_group(args.data, seed_root, checkpoint, PRIMARY, args)
        if index == 0 and not args.primary_only:
            run_group(args.data, seed_root, checkpoint, EXTRAPOLATION, args)

    def path(name, label):
        base = root / ("shared" if label == "original-d1" else name)
        return base / label / "predictions.jsonl"

    for left, right in POOLED:
        compare([path(c.name, left) for c in checkpoints], [path(c.name, right) for c in checkpoints],
                root / "pooled" / f"compare-{right}-vs-{left}.json", log=root / "compare.log", force=True)
    if not args.primary_only:
        first = checkpoints[0].name
        for left, right in PROBES:
            compare(path(first, left), path(first, right),
                    root / first / f"compare-{right}-vs-{left}.json", log=root / "compare.log")

    result = {"checkpoints": [str(item) for item in checkpoints], "limit": args.limit,
              "shared": groups_summary(root / "shared", [label for label, _, _, _ in SHARED]),
              "seeds": {item.name: {"groups": groups_summary(
                  root / item.name, [label for label, _, _, _ in PRIMARY + EXTRAPOLATION]),
                  "comparisons": comparison_summary(root / item.name)} for item in checkpoints},
              "pooled": comparison_summary(root / "pooled")}
    (root / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    primary = read_json(root / "pooled" / "compare-spin-d4-vs-fixed-d4.json")
    print(json.dumps(result["pooled"], indent=2), flush=True)
    print("EXTRAP_DONE" if primary else "EXTRAP_INCOMPLETE", flush=True)


if __name__ == "__main__":
    main()
