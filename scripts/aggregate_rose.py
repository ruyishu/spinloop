"""Aggregate ROSE-SpinLoop benchmark and evaluation results into REPORT.md + index.json."""
import json
from pathlib import Path

ROOT = Path("/data/ibu-bi-ai-share-disk/zk/project/spinloop-rose")


def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main():
    runs = ROOT / "runs"
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    lines = ["# ROSE-SpinLoop Overnight Report", ""]

    # 1. Queue progress
    qdir = ROOT / "queue"
    if qdir.exists():
        counts = {s: len(list((qdir / s).glob("*.json"))) for s in ("pending", "running", "done", "failed") if (qdir / s).exists()}
        lines.append(f"Queue status: {counts}")
        lines.append("")

    # 2. Benchmarks
    for bname in ("bench_1.7B_b1.json", "bench_1.7B_b8.json", "bench_0.6B_b1.json"):
        data = load_json(runs / bname)
        if not data:
            continue
        lines.append(f"## Benchmark: {bname} (`{data.get('dtype')}`, batch={data.get('batch')}, prompt={data.get('prompt_tokens')}, new={data.get('new_tokens')})")
        lines.append("")
        lines.append("| Variant | Prefill ms | Decode ms | Total s | Decode tok/s | KV Cache MB | Peak GB |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in data.get("rows", {}).items():
            lines.append(
                f"| `{k}` | {v['prefill_ms']} | {v['decode_ms']} | {v['total_s']} | {v['decode_tok_s']} | {v['kv_mb']} | {v['peak_gb']} |"
            )
        lines.append("")

    # 3. Eval summaries
    evals = []
    for p in sorted(runs.glob("eval_*/eval_summary.json")):
        d = load_json(p)
        if d:
            d["name"] = p.parent.name
            evals.append(d)

    if evals:
        lines.append("## Accuracy, KV Cache & Throughput")
        lines.append("")
        lines.append("| Run | Arch | Depth | N | Accuracy | Format | Trunc | Mean Tok | tok/s | Max Batch KV MB | Wall s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for e in evals:
            lines.append(
                f"| `{e['name']}` | {e['arch']} | {e['depth']} | {e['n']} | **{e['accuracy']*100:.2f}%** | "
                f"{e['format_rate']*100:.1f}% | {e['truncation_rate']*100:.1f}% | {e['mean_tokens']} | "
                f"{e['tokens_per_second']} | {e['max_batch_kv_mb']} | {e['wall_seconds']} |"
            )
        lines.append("")

    (reports / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (reports / "index.json").write_text(json.dumps({"evals": evals}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {reports / 'REPORT.md'} ({len(evals)} evals)")


if __name__ == "__main__":
    main()
