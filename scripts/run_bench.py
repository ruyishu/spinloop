"""Compute accounting: fixed-shape latency/memory and accuracy under an equal GPU-second budget.

Parameters alone say nothing about serving cost: every extra pass re-reads the whole
frozen backbone. These two stages record what each configuration actually spends and
then buy the single-pass baseline the same wall-clock budget in independent samples.
"""
import argparse
import json
from pathlib import Path

from common import DTYPE, GSM8K, MODEL_06, PYTHON, RUNS, compare, evaluate, read_json, run, summary_row

TARGETS = (
    ("original-d1", None, 1),
    ("single-spin-d1", "single-spin", 1),
    ("spin-d2", "spin", 2),
    ("spin-d4", "spin", 4),
    ("spin-d6", "spin", 6),
)


def latency(root, model, checkpoints):
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    for label, adapter, depth in TARGETS:
        out = root / f"bench-{label}.json"
        if out.is_file():
            rows[label] = read_json(out)
            continue
        command = [PYTHON, "-m", "spinloop.cli", "bench", "--model", str(model), "--local-files-only",
                   "--dtype", DTYPE, "--depth", str(depth), "--prompt-tokens", "256",
                   "--new-tokens", "64", "--repeats", "5", "--out", str(out)]
        if adapter:
            command += ["--adapter", str(Path(checkpoints) / adapter)]
        run(command, root / "bench.log")
        rows[label] = read_json(out)
    (root / "latency.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def budget(root, model, checkpoints, eval_root, limit, seed, batch=16):
    summaries = {label: read_json(Path(eval_root) / label / "eval_summary.json")
                 for label, _, _ in TARGETS}
    per_question = {label: value["total_seconds"] / value["n"] for label, value in summaries.items()
                    if value}
    if "spin-d4" not in per_question or "single-spin-d1" not in per_question:
        raise SystemExit("Run the core matrix before the budget stage")
    samples = max(1, round(per_question["spin-d4"] / per_question["single-spin-d1"]))
    result = {"seconds_per_question": per_question, "matched_samples": samples}
    (root / "budget.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out = root / f"single-spin-d1-s{samples}"
    evaluate(GSM8K / "dev.jsonl", out, model=model, depth=1, adapter=Path(checkpoints) / "single-spin",
             limit=limit, batch=batch, samples=samples, temperature=0.7,
             seed=seed, log=root / "budget.log")
    compare(out / "predictions.jsonl", Path(eval_root) / "spin-d4" / "predictions.jsonl",
            root / "compare-spin-d4-vs-budgeted-single.json", log=root / "budget.log")
    result["matched_group"] = summary_row(out)
    result["comparison"] = read_json(root / "compare-spin-d4-vs-budgeted-single.json")
    (root / "budget.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["latency", "budget", "all"])
    parser.add_argument("--out", default=str(RUNS / "bench"))
    parser.add_argument("--model", default=str(MODEL_06))
    parser.add_argument("--checkpoints", required=False)
    parser.add_argument("--eval-root", help="Directory whose <label>/eval_summary.json are reused")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch", type=int, default=16, help="Keep equal to the core evaluation batch")
    args = parser.parse_args()
    if not args.checkpoints:
        parser.error("--checkpoints is required")
    root = Path(args.out)
    if args.stage in ("latency", "all"):
        print(json.dumps(latency(root, Path(args.model), Path(args.checkpoints)), indent=2), flush=True)
    if args.stage in ("budget", "all"):
        print(json.dumps(budget(root, Path(args.model), Path(args.checkpoints),
                                args.eval_root, args.limit, args.seed, args.batch), indent=2), flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
