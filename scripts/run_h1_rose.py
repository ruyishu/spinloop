"""End-to-end ROSE-SpinLoop experiment runner on H1 (/data/tripplanner-gps-share/.../spinloop)."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/spinloop")
REPO = ROOT / "repo"
PY = sys.executable
EXP = str(REPO / "scripts" / "run_rose_exp.py")

M_06B = str(ROOT / "models" / "Qwen3-0.6B")
M_17B = str(ROOT / "models" / "Qwen3-1.7B")

GSM_TRAIN = str(ROOT / "data" / "gsm8k" / "train.jsonl")
GSM_DEV = str(ROOT / "data" / "gsm8k" / "dev.jsonl")
GSM_TEST = str(ROOT / "data" / "gsm8k" / "test.jsonl")
SVAMP = str(ROOT / "data" / "svamp.jsonl")
HOPS_TRAIN = str(ROOT / "data" / "hops" / "train.jsonl")
HOPS_TEST = str(ROOT / "data" / "hops" / "test.jsonl")

RUNS = ROOT / "runs" / "rose_v2"
REPORTS = ROOT / "reports"
HARD_STOP = datetime.strptime("2026-11-22 17:45:00", "%Y-%m-%d %H:%M:%S").timestamp()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_step(name, cmd, done_marker):
    if time.time() >= HARD_STOP:
        log(f"HARD_STOP reached, skipping {name}")
        return False
    marker = Path(done_marker)
    if marker.exists():
        log(f"SKIP {name} (exists: {marker})")
        return True
    log(f"START {name}")
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    p = subprocess.run(cmd, env=env)
    mins = round((time.time() - t0) / 60, 2)
    log(f"{'DONE' if p.returncode == 0 else 'FAIL'} {name} rc={p.returncode} ({mins} min)")
    write_report()
    return p.returncode == 0


def compare_pairs(name, base_preds, var_preds, out_json):
    if Path(out_json).exists() or not all(Path(p).exists() for p in base_preds + var_preds):
        return
    cmd = [
        PY, "-m", "spinloop.cli", "compare",
        "--baseline", *base_preds,
        "--variant", *var_preds,
        "--out", out_json,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    subprocess.run(cmd, env=env, capture_output=True)


def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_report():
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = ["# ROSE-SpinLoop (H1) Experiment Report", ""]
    lines.append(f"Updated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append("")

    for bfile in ("bench_0.6B_b1.json", "bench_1.7B_b1.json", "bench_1.7B_b8.json"):
        data = load_json(RUNS / bfile)
        if not data:
            continue
        lines.append(f"## Benchmark `{bfile}` (`{data['dtype']}`, batch={data['batch']})")
        lines.append("")
        lines.append("| Variant | Prefill ms | Decode ms | Total s | Decode tok/s | KV MB | Peak GB |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in data["rows"].items():
            lines.append(
                f"| `{k}` | {v['prefill_ms']} | {v['decode_ms']} | {v['total_s']} | {v['decode_tok_s']} | {v['kv_mb']} | {v['peak_gb']} |"
            )
        lines.append("")

    evals = []
    for p in sorted(RUNS.glob("eval_*/eval_summary.json")):
        d = load_json(p)
        if d:
            d["name"] = p.parent.name
            evals.append(d)
    if evals:
        lines.append("## Evaluation Matrix")
        lines.append("")
        lines.append("| Run | Arch | Depth | N | Strict Acc | Relaxed Acc | Format | Trunc | Mean Tok | tok/s | Max KV MB | Wall s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for e in evals:
            rel = e.get("relaxed_accuracy", e["accuracy"])
            lines.append(
                f"| `{e['name']}` | {e['arch']} | {e['depth']} | {e['n']} | **{e['accuracy']*100:.2f}%** | "
                f"{rel*100:.2f}% | {e['format_rate']*100:.1f}% | {e['truncation_rate']*100:.1f}% | {e['mean_tokens']} | "
                f"{e['tokens_per_second']} | {e['max_batch_kv_mb']} | {e['wall_seconds']} |"
            )
        lines.append("")

    hop_evals = [e for e in evals if "by_hop" in e]
    if hop_evals:
        lines.append("## Multi-Hop Breakdown (Hops 1-8)")
        lines.append("")
        lines.append("| Run | " + " | ".join(f"H{h}" for h in range(1, 9)) + " |")
        lines.append("|---|" + "|".join("---:" for _ in range(1, 9)) + "|")
        for e in hop_evals:
            bh = e["by_hop"]
            vals = " | ".join(f"{bh.get(str(h), 0)*100:.1f}%" for h in range(1, 9))
            lines.append(f"| `{e['name']}` | {vals} |")
        lines.append("")

    comps = []
    for p in sorted((RUNS / "compare").glob("*.json")) if (RUNS / "compare").exists() else []:
        c = load_json(p)
        if c:
            comps.append((p.stem, c))
    if comps:
        lines.append("## Paired Bootstrap Comparisons")
        lines.append("")
        lines.append("| Comparison | Delta (pp) | 95% CI (pp) | W2R | R2W |")
        lines.append("|---|---:|---|---:|---:|")
        for name, c in comps:
            w2r = sum(x["wrong_to_right"] for x in c["pairs"])
            r2w = sum(x["right_to_wrong"] for x in c["pairs"])
            ci = [round(x, 2) for x in c["question_bootstrap_95_pp"]]
            lines.append(f"| `{name}` | {c['mean_delta_pp']:+.2f} | {ci} | {w2r} | {r2w} |")
        lines.append("")

    (REPORTS / "ROSE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "rose_index.json").write_text(json.dumps({"evals": evals}, indent=2) + "\n", encoding="utf-8")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "compare").mkdir(parents=True, exist_ok=True)

    # Stage 0: Gates & Speed/KV Benchmarks
    for tag, model in (("0.6B", M_06B), ("1.7B", M_17B)):
        run_step(f"gate-{tag}", [PY, EXP, "gate", "--model", model, "--dtype", "bf16",
                                  "--out", str(RUNS / f"gate_{tag}.json")], RUNS / f"gate_{tag}.json")
    for tag, model, bsz in (("0.6B", M_06B, 1), ("1.7B", M_17B, 1), ("1.7B", M_17B, 8)):
        run_step(f"bench-{tag}-b{bsz}", [
            PY, EXP, "bench", "--model", model, "--dtype", "bf16",
            "--batch", str(bsz), "--prompt-tokens", "256", "--new-tokens", "128", "--repeats", "3",
            "--out", str(RUNS / f"bench_{tag}_b{bsz}.json"),
        ], RUNS / f"bench_{tag}_b{bsz}.json")

    # Stage 1: 0.6B GSM8K Primary Matrix (seed 2026, full 1319 test + 512 dev)
    run_step("eval-0.6b-orig-test", [
        PY, EXP, "eval", "--model", M_06B, "--arch", "core-spin", "--mode", "none",
        "--depth", "1", "--dtype", "bf16", "--data", GSM_TEST, "--max-new", "256",
        "--batch", "32", "--overwrite", "--out", str(RUNS / "eval_0.6b_orig_test"),
    ], RUNS / "eval_0.6b_orig_test" / "eval_summary.json")

    # CoreSpin ablations on 0.6B GSM8K
    core06_specs = [
        ("core_0.6b_m7_spin_s2026", "spin", 10, 17, (1, 2, 3, 4, 6)),
        ("core_0.6b_m7_fixed_s2026", "fixed-spin", 10, 17, (2, 4)),
        ("core_0.6b_m7_nospin_s2026", "none", 10, 17, (2, 4)),
        ("core_0.6b_m14_spin_s2026", "spin", 7, 21, (2, 4)),
    ]
    for name, mode, cs, ce, depths in core06_specs:
        adir = RUNS / name
        ok = run_step(f"train-{name}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
            "--mode", mode, "--core-start", str(cs), "--core-end", str(ce),
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", "5e-4", "--seed", "2026",
            "--data", GSM_TRAIN, "--overwrite", "--out", str(adir),
        ], adir / "adapter.safetensors")
        if ok:
            for d in depths:
                run_step(f"eval-{name}-d{d}-test", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_{name}_d{d}_test"),
                ], RUNS / f"eval_{name}_d{d}_test" / "eval_summary.json")

    # PromptFoldedSpin on 0.6B GSM8K (SFT + Distill from CoreSpin d4)
    pf06 = RUNS / "pf_0.6b_s2026"
    if run_step("train-pf-0.6b-s2026", [
        PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", "3e-4",
        "--seed", "2026", "--data", GSM_TRAIN, "--overwrite", "--out", str(pf06),
    ], pf06 / "adapter.safetensors"):
        run_step("eval-pf-0.6b-s2026-test", [
            PY, EXP, "eval", "--adapter", str(pf06), "--depth", "1", "--dtype", "bf16",
            "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
            "--out", str(RUNS / "eval_pf_0.6b_s2026_test"),
        ], RUNS / "eval_pf_0.6b_s2026_test" / "eval_summary.json")

    if (RUNS / "core_0.6b_m7_spin_s2026" / "adapter.safetensors").exists():
        pf06_d = RUNS / "pf_0.6b_distill_s2026"
        if run_step("train-pf-0.6b-distill-s2026", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
            "--teacher-core", str(RUNS / "core_0.6b_m7_spin_s2026"), "--teacher-depth", "4",
            "--kl-weight", "0.5", "--epochs", "2", "--batch-size", "16", "--microbatch", "4",
            "--lr", "3e-4", "--seed", "2026", "--data", GSM_TRAIN, "--overwrite", "--out", str(pf06_d),
        ], pf06_d / "adapter.safetensors"):
            run_step("eval-pf-0.6b-distill-test", [
                PY, EXP, "eval", "--adapter", str(pf06_d), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_0.6b_distill_s2026_test"),
            ], RUNS / "eval_pf_0.6b_distill_s2026_test" / "eval_summary.json")

    # Stage 2: 1.7B Scale Replication (GSM8K + SVAMP)
    run_step("eval-1.7b-orig-gsm", [
        PY, EXP, "eval", "--model", M_17B, "--arch", "core-spin", "--mode", "none",
        "--depth", "1", "--dtype", "bf16", "--data", GSM_TEST, "--max-new", "256",
        "--batch", "32", "--overwrite", "--out", str(RUNS / "eval_1.7b_orig_gsm"),
    ], RUNS / "eval_1.7b_orig_gsm" / "eval_summary.json")
    run_step("eval-1.7b-orig-svamp", [
        PY, EXP, "eval", "--model", M_17B, "--arch", "core-spin", "--mode", "none",
        "--depth", "1", "--dtype", "bf16", "--data", SVAMP, "--max-new", "256",
        "--batch", "32", "--overwrite", "--out", str(RUNS / "eval_1.7b_orig_svamp"),
    ], RUNS / "eval_1.7b_orig_svamp" / "eval_summary.json")

    core17 = RUNS / "core_1.7b_m7_spin_s2026"
    if run_step("train-core-1.7b-m7-spin", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
        "--mode", "spin", "--core-start", "10", "--core-end", "17",
        "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
        "--batch-size", "16", "--microbatch", "4", "--lr", "5e-4", "--seed", "2026",
        "--data", GSM_TRAIN, "--overwrite", "--out", str(core17),
    ], core17 / "adapter.safetensors"):
        for d in (1, 2, 3, 4):
            run_step(f"eval-core-1.7b-d{d}-gsm", [
                PY, EXP, "eval", "--adapter", str(core17), "--depth", str(d), "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_core_1.7b_m7_spin_s2026_d{d}_gsm"),
            ], RUNS / f"eval_core_1.7b_m7_spin_s2026_d{d}_gsm" / "eval_summary.json")
        for d in (2, 4):
            run_step(f"eval-core-1.7b-d{d}-svamp", [
                PY, EXP, "eval", "--adapter", str(core17), "--depth", str(d), "--dtype", "bf16",
                "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_core_1.7b_m7_spin_s2026_d{d}_svamp"),
            ], RUNS / f"eval_core_1.7b_m7_spin_s2026_d{d}_svamp" / "eval_summary.json")

    core17_fix = RUNS / "core_1.7b_m7_fixed_s2026"
    if run_step("train-core-1.7b-m7-fixed", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
        "--mode", "fixed-spin", "--core-start", "10", "--core-end", "17",
        "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
        "--batch-size", "16", "--microbatch", "4", "--lr", "5e-4", "--seed", "2026",
        "--data", GSM_TRAIN, "--overwrite", "--out", str(core17_fix),
    ], core17_fix / "adapter.safetensors"):
        for d in (2, 4):
            run_step(f"eval-core-1.7b-fixed-d{d}-gsm", [
                PY, EXP, "eval", "--adapter", str(core17_fix), "--depth", str(d), "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_core_1.7b_m7_fixed_s2026_d{d}_gsm"),
            ], RUNS / f"eval_core_1.7b_m7_fixed_s2026_d{d}_gsm" / "eval_summary.json")

    pf17 = RUNS / "pf_1.7b_s2026"
    if run_step("train-pf-1.7b-s2026", [
        PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", "3e-4",
        "--seed", "2026", "--data", GSM_TRAIN, "--overwrite", "--out", str(pf17),
    ], pf17 / "adapter.safetensors"):
        run_step("eval-pf-1.7b-gsm", [
            PY, EXP, "eval", "--adapter", str(pf17), "--depth", "1", "--dtype", "bf16",
            "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
            "--out", str(RUNS / "eval_pf_1.7b_s2026_gsm"),
        ], RUNS / "eval_pf_1.7b_s2026_gsm" / "eval_summary.json")
        run_step("eval-pf-1.7b-svamp", [
            PY, EXP, "eval", "--adapter", str(pf17), "--depth", "1", "--dtype", "bf16",
            "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
            "--out", str(RUNS / "eval_pf_1.7b_s2026_svamp"),
        ], RUNS / "eval_pf_1.7b_s2026_svamp" / "eval_summary.json")

    if (core17 / "adapter.safetensors").exists():
        pf17_d = RUNS / "pf_1.7b_distill_s2026"
        if run_step("train-pf-1.7b-distill", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
            "--teacher-core", str(core17), "--teacher-depth", "4", "--kl-weight", "0.5",
            "--epochs", "2", "--batch-size", "16", "--microbatch", "2", "--lr", "3e-4",
            "--seed", "2026", "--data", GSM_TRAIN, "--overwrite", "--out", str(pf17_d),
        ], pf17_d / "adapter.safetensors"):
            run_step("eval-pf-1.7b-distill-gsm", [
                PY, EXP, "eval", "--adapter", str(pf17_d), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_1.7b_distill_s2026_gsm"),
            ], RUNS / "eval_pf_1.7b_distill_s2026_gsm" / "eval_summary.json")

    # Stage 3: Multi-Hop Graph Lookup (0.6B, 1-4 train -> 1-8 test)
    run_step("eval-hops-orig", [
        PY, EXP, "eval", "--model", M_06B, "--arch", "core-spin", "--mode", "none",
        "--depth", "1", "--dtype", "bf16", "--data", HOPS_TEST, "--max-new", "16",
        "--batch", "64", "--overwrite", "--out", str(RUNS / "eval_hops_orig_d1"),
    ], RUNS / "eval_hops_orig_d1" / "eval_summary.json")

    for mode in ("spin", "fixed-spin"):
        hdir = RUNS / f"hops_core_{mode}_s2026"
        if run_step(f"train-hops-core-{mode}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
            "--mode", mode, "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "8", "--max-length", "256",
            "--lr", "5e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hdir),
        ], hdir / "adapter.safetensors"):
            for d in ((1, 2, 4, 6) if mode == "spin" else (2, 4)):
                run_step(f"eval-hops-core-{mode}-d{d}", [
                    PY, EXP, "eval", "--adapter", str(hdir), "--depth", str(d), "--dtype", "bf16",
                    "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
                    "--out", str(RUNS / f"eval_hops_core_{mode}_d{d}"),
                ], RUNS / f"eval_hops_core_{mode}_d{d}" / "eval_summary.json")

    hpf = RUNS / "hops_pf_s2026"
    if run_step("train-hops-pf", [
        PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "8", "--max-length", "256",
        "--lr", "3e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hpf),
    ], hpf / "adapter.safetensors"):
        run_step("eval-hops-pf", [
            PY, EXP, "eval", "--adapter", str(hpf), "--depth", "1", "--dtype", "bf16",
            "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
            "--out", str(RUNS / "eval_hops_pf_d1"),
        ], RUNS / "eval_hops_pf_d1" / "eval_summary.json")

    # Stage 4: Multi-seed replications (2027, 2028) for paired bootstrap
    for seed in (2027, 2028):
        c06_s = RUNS / f"core_0.6b_m7_spin_s{seed}"
        if run_step(f"train-core-0.6b-s{seed}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
            "--mode", "spin", "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", "5e-4", "--seed", str(seed),
            "--data", GSM_TRAIN, "--overwrite", "--out", str(c06_s),
        ], c06_s / "adapter.safetensors"):
            for d in (2, 4):
                run_step(f"eval-core-0.6b-s{seed}-d{d}", [
                    PY, EXP, "eval", "--adapter", str(c06_s), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_core_0.6b_m7_spin_s{seed}_d{d}_test"),
                ], RUNS / f"eval_core_0.6b_m7_spin_s{seed}_d{d}_test" / "eval_summary.json")

        pf06_s = RUNS / f"pf_0.6b_s{seed}"
        if run_step(f"train-pf-0.6b-s{seed}", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
            "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", "3e-4",
            "--seed", str(seed), "--data", GSM_TRAIN, "--overwrite", "--out", str(pf06_s),
        ], pf06_s / "adapter.safetensors"):
            run_step(f"eval-pf-0.6b-s{seed}", [
                PY, EXP, "eval", "--adapter", str(pf06_s), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_pf_0.6b_s{seed}_test"),
            ], RUNS / f"eval_pf_0.6b_s{seed}_test" / "eval_summary.json")

    for seed in (2027, 2028):
        c17_s = RUNS / f"core_1.7b_m7_spin_s{seed}"
        if run_step(f"train-core-1.7b-s{seed}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
            "--mode", "spin", "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", "5e-4", "--seed", str(seed),
            "--data", GSM_TRAIN, "--overwrite", "--out", str(c17_s),
        ], c17_s / "adapter.safetensors"):
            for d in (2, 4):
                run_step(f"eval-core-1.7b-s{seed}-d{d}", [
                    PY, EXP, "eval", "--adapter", str(c17_s), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_core_1.7b_m7_spin_s{seed}_d{d}_gsm"),
                ], RUNS / f"eval_core_1.7b_m7_spin_s{seed}_d{d}_gsm" / "eval_summary.json")

    # Pooled paired comparisons
    compare_pairs(
        "0.6B-core-d4-vs-orig",
        [str(RUNS / "eval_0.6b_orig_test" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_core_0.6b_m7_spin_s{s}_d4_test" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "06b_core_d4_vs_orig.json"),
    )
    compare_pairs(
        "0.6B-pf-vs-orig",
        [str(RUNS / "eval_0.6b_orig_test" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_pf_0.6b_s{s}_test" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "06b_pf_vs_orig.json"),
    )
    compare_pairs(
        "1.7B-core-d4-vs-orig",
        [str(RUNS / "eval_1.7b_orig_gsm" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_core_1.7b_m7_spin_s{s}_d4_gsm" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "17b_core_d4_vs_orig.json"),
    )
    write_report()
    log("ALL H1 ROSE-SPINLOOP STAGES FINISHED.")


if __name__ == "__main__":
    main()
