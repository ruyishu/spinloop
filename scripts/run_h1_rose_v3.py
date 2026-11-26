"""ROSE-SpinLoop v3 H1 overnight runner: QK-safe CoreSpin, fast bf16 PromptFolded, On-Policy + KL Anchor."""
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
GSM_TEST = str(ROOT / "data" / "gsm8k" / "test.jsonl")
SVAMP = str(ROOT / "data" / "svamp.jsonl")
HOPS_TRAIN = str(ROOT / "data" / "hops" / "train.jsonl")
HOPS_TEST = str(ROOT / "data" / "hops" / "test.jsonl")

V2_RUNS = ROOT / "runs" / "rose_v2"
RUNS = ROOT / "runs" / "rose_v3"
SELF_17B = RUNS / "data" / "train_self_1.7b.jsonl"
SELF_06B = RUNS / "data" / "train_self_0.6b.jsonl"
REPORTS = ROOT / "reports"
HARD_STOP = datetime.strptime("2026-11-24 11:45:00", "%Y-%m-%d %H:%M:%S").timestamp()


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


def compare_pairs(base_preds, var_preds, out_json):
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
    lines = ["# ROSE-SpinLoop v3 (H1) Experiment Report", ""]
    lines.append(f"Updated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append("")

    for bfile in ("bench_v3_1.7B_b1.json", "bench_v3_1.7B_b8.json"):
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

    for sfile in (SELF_17B.with_suffix(".summary.json"), SELF_06B.with_suffix(".summary.json")):
        sd = load_json(sfile)
        if sd:
            lines.append(f"- Self-gen `{sfile.stem}`: kept `{sd['kept']}/{sd['total']}` ({sd['coverage']*100:.1f}%) in `{sd['wall_seconds']}s`")
    lines.append("")

    evals = []
    for p in sorted(RUNS.glob("eval_*/eval_summary.json")):
        d = load_json(p)
        if d:
            d["name"] = p.parent.name
            evals.append(d)
    if evals:
        lines.append("## v3 Evaluation Matrix")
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
        lines.append("## v3 Multi-Hop Breakdown (Hops 1-8)")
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

    (REPORTS / "ROSE_V3_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "rose_v3_index.json").write_text(json.dumps({"evals": evals}, indent=2) + "\n", encoding="utf-8")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "data").mkdir(parents=True, exist_ok=True)
    (RUNS / "compare").mkdir(parents=True, exist_ok=True)

    # Stage 0: Pure-bf16 PromptFolded & stride=2 / v-only speed benchmarks on H20
    for bsz in (1, 8):
        run_step(f"bench-v3-1.7B-b{bsz}", [
            PY, EXP, "bench", "--model", M_17B, "--dtype", "bf16",
            "--batch", str(bsz), "--prompt-tokens", "256", "--new-tokens", "128", "--repeats", "3",
            "--out", str(RUNS / f"bench_v3_1.7B_b{bsz}.json"),
        ], RUNS / f"bench_v3_1.7B_b{bsz}.json")

    # Stage 1: On-Policy Self-CoT Generation (1.7B and 0.6B, full train set)
    run_step("selfgen-1.7b", [
        PY, EXP, "selfgen", "--model", M_17B, "--dtype", "bf16",
        "--data", GSM_TRAIN, "--batch", "64", "--max-new", "256",
        "--samples", "4", "--seed", "2026", "--overwrite", "--out", str(SELF_17B),
    ], SELF_17B)

    run_step("selfgen-0.6b", [
        PY, EXP, "selfgen", "--model", M_06B, "--dtype", "bf16",
        "--data", GSM_TRAIN, "--batch", "64", "--max-new", "256",
        "--samples", "4", "--seed", "2026", "--overwrite", "--out", str(SELF_06B),
    ], SELF_06B)

    # Stage 2: Qwen3-1.7B On-Policy + Anchor-KL + QK-Safe CoreSpin (GSM8K + SVAMP)
    pf17_specs = [
        ("pf_1.7b_s1_onpolicy_s2026", 1, "qv", 1e-4, 0.25),
        ("pf_1.7b_s2_onpolicy_s2026", 2, "qv", 1e-4, 0.25),
        ("pf_1.7b_vonly_onpolicy_s2026", 1, "v", 1e-4, 0.25),
    ]
    for name, stride, rtarget, lr, akl in pf17_specs:
        adir = RUNS / name
        if run_step(f"train-{name}", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
            "--layer-stride", str(stride), "--rot-targets", rtarget,
            "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", str(lr),
            "--anchor-kl", str(akl), "--seed", "2026", "--data", str(SELF_17B),
            "--overwrite", "--out", str(adir),
        ], adir / "adapter.safetensors"):
            run_step(f"eval-{name}-gsm", [
                PY, EXP, "eval", "--adapter", str(adir), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_{name}_gsm"),
            ], RUNS / f"eval_{name}_gsm" / "eval_summary.json")
            run_step(f"eval-{name}-svamp", [
                PY, EXP, "eval", "--adapter", str(adir), "--depth", "1", "--dtype", "bf16",
                "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_{name}_svamp"),
            ], RUNS / f"eval_{name}_svamp" / "eval_summary.json")

    core17_specs = [
        ("core_1.7b_vonly_onpolicy_s2026", "spin", "v", (2, 3, 4)),
        ("core_1.7b_nospin_onpolicy_s2026", "none", "v", (2, 4)),
    ]
    for name, mode, rtarget, depths in core17_specs:
        adir = RUNS / name
        if run_step(f"train-{name}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
            "--mode", mode, "--rot-targets", rtarget, "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", "2e-4", "--anchor-kl", "0.25",
            "--seed", "2026", "--data", str(SELF_17B), "--overwrite", "--out", str(adir),
        ], adir / "adapter.safetensors"):
            for d in depths:
                run_step(f"eval-{name}-d{d}-gsm", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_{name}_d{d}_gsm"),
                ], RUNS / f"eval_{name}_d{d}_gsm" / "eval_summary.json")
            for d in (2, 4):
                run_step(f"eval-{name}-d{d}-svamp", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", str(d), "--dtype", "bf16",
                    "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_{name}_d{d}_svamp"),
                ], RUNS / f"eval_{name}_d{d}_svamp" / "eval_summary.json")

    # Distill CoreSpin-1.7B (v-only d=4) -> 1-pass PromptFolded
    c17_v = RUNS / "core_1.7b_vonly_onpolicy_s2026"
    if (c17_v / "adapter.safetensors").exists():
        pf17_dv = RUNS / "pf_1.7b_distill_vonly_s2026"
        if run_step("train-pf-1.7b-distill-vonly", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
            "--teacher-core", str(c17_v), "--teacher-depth", "4", "--kl-weight", "0.5",
            "--anchor-kl", "0.1", "--epochs", "2", "--batch-size", "16", "--microbatch", "2",
            "--lr", "1e-4", "--seed", "2026", "--data", str(SELF_17B), "--overwrite", "--out", str(pf17_dv),
        ], pf17_dv / "adapter.safetensors"):
            run_step("eval-pf-1.7b-distill-vonly-gsm", [
                PY, EXP, "eval", "--adapter", str(pf17_dv), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_1.7b_distill_vonly_s2026_gsm"),
            ], RUNS / "eval_pf_1.7b_distill_vonly_s2026_gsm" / "eval_summary.json")
            run_step("eval-pf-1.7b-distill-vonly-svamp", [
                PY, EXP, "eval", "--adapter", str(pf17_dv), "--depth", "1", "--dtype", "bf16",
                "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_1.7b_distill_vonly_s2026_svamp"),
            ], RUNS / "eval_pf_1.7b_distill_vonly_s2026_svamp" / "eval_summary.json")

    # CoreSpin-1.7B with fresh core-only KV (m=7 -> 1.25x KV at d=2, 1.75x at d=4) + distill -> 1-pass PF
    c17_qkv = RUNS / "core_1.7b_qkv_freshkv_onpolicy_s2026"
    if run_step("train-core-1.7b-qkv-freshkv", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
        "--mode", "spin", "--rot-targets", "qkv", "--no-share-kv", "--init-gate", "0.15",
        "--core-start", "10", "--core-end", "17", "--min-depth", "2", "--max-depth", "4",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", "2e-4",
        "--anchor-kl", "0.25", "--seed", "2026", "--data", str(SELF_17B),
        "--overwrite", "--out", str(c17_qkv),
    ], c17_qkv / "adapter.safetensors"):
        for d in (2, 3, 4):
            run_step(f"eval-core-1.7b-qkv-freshkv-d{d}-gsm", [
                PY, EXP, "eval", "--adapter", str(c17_qkv), "--depth", str(d), "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_core_1.7b_qkv_freshkv_onpolicy_s2026_d{d}_gsm"),
            ], RUNS / f"eval_core_1.7b_qkv_freshkv_onpolicy_s2026_d{d}_gsm" / "eval_summary.json")
        for d in (2, 4):
            run_step(f"eval-core-1.7b-qkv-freshkv-d{d}-svamp", [
                PY, EXP, "eval", "--adapter", str(c17_qkv), "--depth", str(d), "--dtype", "bf16",
                "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_core_1.7b_qkv_freshkv_onpolicy_s2026_d{d}_svamp"),
            ], RUNS / f"eval_core_1.7b_qkv_freshkv_onpolicy_s2026_d{d}_svamp" / "eval_summary.json")

        pf17_dq = RUNS / "pf_1.7b_distill_qkv_s2026"
        if run_step("train-pf-1.7b-distill-qkv", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
            "--teacher-core", str(c17_qkv), "--teacher-depth", "4", "--kl-weight", "0.5",
            "--anchor-kl", "0.1", "--epochs", "2", "--batch-size", "16", "--microbatch", "2",
            "--lr", "1e-4", "--seed", "2026", "--data", str(SELF_17B), "--overwrite", "--out", str(pf17_dq),
        ], pf17_dq / "adapter.safetensors"):
            run_step("eval-pf-1.7b-distill-qkv-gsm", [
                PY, EXP, "eval", "--adapter", str(pf17_dq), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_1.7b_distill_qkv_s2026_gsm"),
            ], RUNS / "eval_pf_1.7b_distill_qkv_s2026_gsm" / "eval_summary.json")
            run_step("eval-pf-1.7b-distill-qkv-svamp", [
                PY, EXP, "eval", "--adapter", str(pf17_dq), "--depth", "1", "--dtype", "bf16",
                "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / "eval_pf_1.7b_distill_qkv_s2026_svamp"),
            ], RUNS / "eval_pf_1.7b_distill_qkv_s2026_svamp" / "eval_summary.json")

    # Stage 3: Qwen3-0.6B Mechanism Ablations (QK-safe vs v2 + On-Policy)
    c06_specs = [
        ("core_0.6b_vonly_onpolicy_s2026", "spin", "v", str(SELF_06B), 2e-4, 0.25),
        ("core_0.6b_nospin_onpolicy_s2026", "none", "v", str(SELF_06B), 2e-4, 0.25),
        ("core_0.6b_vonly_sft_s2026", "spin", "v", GSM_TRAIN, 2e-4, 0.0),
    ]
    for name, mode, rtarget, data_p, lr, akl in c06_specs:
        adir = RUNS / name
        if run_step(f"train-{name}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
            "--mode", mode, "--rot-targets", rtarget, "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", str(lr), "--anchor-kl", str(akl),
            "--seed", "2026", "--data", data_p, "--overwrite", "--out", str(adir),
        ], adir / "adapter.safetensors"):
            for d in (2, 4):
                run_step(f"eval-{name}-d{d}", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_{name}_d{d}_test"),
                ], RUNS / f"eval_{name}_d{d}_test" / "eval_summary.json")

    for name, rtarget in (("pf_0.6b_onpolicy_s2026", "qv"), ("pf_0.6b_vonly_onpolicy_s2026", "v")):
        adir = RUNS / name
        if run_step(f"train-{name}", [
            PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
            "--rot-targets", rtarget, "--epochs", "2", "--batch-size", "16", "--microbatch", "4",
            "--lr", "1e-4", "--anchor-kl", "0.25", "--seed", "2026", "--data", str(SELF_06B),
            "--overwrite", "--out", str(adir),
        ], adir / "adapter.safetensors"):
            run_step(f"eval-{name}-test", [
                PY, EXP, "eval", "--adapter", str(adir), "--depth", "1", "--dtype", "bf16",
                "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                "--out", str(RUNS / f"eval_{name}_test"),
            ], RUNS / f"eval_{name}_test" / "eval_summary.json")

    # Stage 4: Multi-Hop 1-8 Extrapolation Diagnosis (0.6B)
    hc_v = RUNS / "hops_core_vonly_1xkv"
    if run_step("train-hops-core-vonly-1xkv", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
        "--mode", "spin", "--rot-targets", "v", "--init-gate", "0.2",
        "--core-start", "10", "--core-end", "17", "--min-depth", "2", "--max-depth", "4",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "8", "--max-length", "256",
        "--lr", "5e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hc_v),
    ], hc_v / "adapter.safetensors"):
        for d in (2, 4, 6):
            run_step(f"eval-hops-core-vonly-d{d}", [
                PY, EXP, "eval", "--adapter", str(hc_v), "--depth", str(d), "--dtype", "bf16",
                "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
                "--out", str(RUNS / f"eval_hops_core_vonly_d{d}"),
            ], RUNS / f"eval_hops_core_vonly_d{d}" / "eval_summary.json")

    hc_qkv = RUNS / "hops_core_qkv_freshkv"
    if run_step("train-hops-core-qkv-freshkv", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
        "--mode", "spin", "--rot-targets", "qkv", "--no-share-kv", "--init-gate", "0.25",
        "--core-start", "10", "--core-end", "17", "--min-depth", "2", "--max-depth", "4",
        "--epochs", "2", "--batch-size", "16", "--microbatch", "8", "--max-length", "256",
        "--lr", "5e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hc_qkv),
    ], hc_qkv / "adapter.safetensors"):
        for d in (2, 4, 6):
            run_step(f"eval-hops-core-qkv-freshkv-d{d}", [
                PY, EXP, "eval", "--adapter", str(hc_qkv), "--depth", str(d), "--dtype", "bf16",
                "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
                "--out", str(RUNS / f"eval_hops_core_qkv_freshkv_d{d}"),
            ], RUNS / f"eval_hops_core_qkv_freshkv_d{d}" / "eval_summary.json")

    hpf4 = RUNS / "hops_pf_latent4_s2026"
    if run_step("train-hops-pf-latent4", [
        PY, EXP, "train", "--arch", "prompt-folded", "--model", M_06B, "--dtype", "bf16",
        "--num-latents", "32", "--latent-steps", "4", "--epochs", "3",
        "--batch-size", "16", "--microbatch", "8", "--max-length", "256",
        "--lr", "3e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hpf4),
    ], hpf4 / "adapter.safetensors"):
        run_step("eval-hops-pf-latent4", [
            PY, EXP, "eval", "--adapter", str(hpf4), "--depth", "1", "--dtype", "bf16",
            "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
            "--out", str(RUNS / "eval_hops_pf_latent4_d1"),
        ], RUNS / "eval_hops_pf_latent4_d1" / "eval_summary.json")

    hc_m14 = RUNS / "hops_core_m14_qkv_freshkv_d2to6"
    if run_step("train-hops-core-m14-qkv-d2to6", [
        PY, EXP, "train", "--arch", "core-spin", "--model", M_06B, "--dtype", "bf16",
        "--mode", "spin", "--rot-targets", "qkv", "--no-share-kv", "--init-gate", "0.5",
        "--core-start", "7", "--core-end", "21", "--min-depth", "2", "--max-depth", "6",
        "--epochs", "3", "--batch-size", "16", "--microbatch", "4", "--max-length", "256",
        "--lr", "5e-4", "--seed", "2026", "--data", HOPS_TRAIN, "--overwrite", "--out", str(hc_m14),
    ], hc_m14 / "adapter.safetensors"):
        for d in (2, 4, 6, 8):
            run_step(f"eval-hops-core-m14-d{d}", [
                PY, EXP, "eval", "--adapter", str(hc_m14), "--depth", str(d), "--dtype", "bf16",
                "--data", HOPS_TEST, "--max-new", "16", "--batch", "64", "--overwrite",
                "--out", str(RUNS / f"eval_hops_core_m14_qkv_d{d}"),
            ], RUNS / f"eval_hops_core_m14_qkv_d{d}" / "eval_summary.json")

    # Stage 5: 3-seed replication (2027, 2028) for winning 1.7B on-policy arms
    for seed in (2027, 2028):
        for tag, stride in (("s1", 1), ("s2", 2)):
            adir = RUNS / f"pf_1.7b_{tag}_onpolicy_s{seed}"
            if run_step(f"train-pf-1.7b-{tag}-s{seed}", [
                PY, EXP, "train", "--arch", "prompt-folded", "--model", M_17B, "--dtype", "bf16",
                "--layer-stride", str(stride), "--rot-targets", "qv",
                "--epochs", "2", "--batch-size", "16", "--microbatch", "4", "--lr", "1e-4",
                "--anchor-kl", "0.25", "--seed", str(seed), "--data", str(SELF_17B),
                "--overwrite", "--out", str(adir),
            ], adir / "adapter.safetensors"):
                run_step(f"eval-pf-1.7b-{tag}-s{seed}-gsm", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", "1", "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_pf_1.7b_{tag}_onpolicy_s{seed}_gsm"),
                ], RUNS / f"eval_pf_1.7b_{tag}_onpolicy_s{seed}_gsm" / "eval_summary.json")
                run_step(f"eval-pf-1.7b-{tag}-s{seed}-svamp", [
                    PY, EXP, "eval", "--adapter", str(adir), "--depth", "1", "--dtype", "bf16",
                    "--data", SVAMP, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_pf_1.7b_{tag}_onpolicy_s{seed}_svamp"),
                ], RUNS / f"eval_pf_1.7b_{tag}_onpolicy_s{seed}_svamp" / "eval_summary.json")

        c17_s = RUNS / f"core_1.7b_vonly_onpolicy_s{seed}"
        if run_step(f"train-core-1.7b-vonly-s{seed}", [
            PY, EXP, "train", "--arch", "core-spin", "--model", M_17B, "--dtype", "bf16",
            "--mode", "spin", "--rot-targets", "v", "--core-start", "10", "--core-end", "17",
            "--min-depth", "2", "--max-depth", "4", "--epochs", "2",
            "--batch-size", "16", "--microbatch", "4", "--lr", "2e-4", "--anchor-kl", "0.25",
            "--seed", str(seed), "--data", str(SELF_17B), "--overwrite", "--out", str(c17_s),
        ], c17_s / "adapter.safetensors"):
            for d in (2, 4):
                run_step(f"eval-core-1.7b-vonly-s{seed}-d{d}-gsm", [
                    PY, EXP, "eval", "--adapter", str(c17_s), "--depth", str(d), "--dtype", "bf16",
                    "--data", GSM_TEST, "--max-new", "256", "--batch", "32", "--overwrite",
                    "--out", str(RUNS / f"eval_core_1.7b_vonly_onpolicy_s{seed}_d{d}_gsm"),
                ], RUNS / f"eval_core_1.7b_vonly_onpolicy_s{seed}_d{d}_gsm" / "eval_summary.json")

    compare_pairs(
        [str(V2_RUNS / "eval_0.6b_orig_test" / "predictions.jsonl")],
        [str(RUNS / "eval_core_0.6b_vonly_onpolicy_s2026_d2_test" / "predictions.jsonl")],
        str(RUNS / "compare" / "06b_vonly_d2_vs_orig.json"),
    )
    compare_pairs(
        [str(V2_RUNS / "eval_0.6b_orig_test" / "predictions.jsonl")],
        [str(RUNS / "eval_pf_0.6b_onpolicy_s2026_test" / "predictions.jsonl")],
        str(RUNS / "compare" / "06b_pf_onpolicy_vs_orig.json"),
    )
    compare_pairs(
        [str(V2_RUNS / "eval_1.7b_orig_gsm" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_pf_1.7b_s1_onpolicy_s{s}_gsm" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "17b_pf_s1_onpolicy_vs_orig_strict.json"),
    )
    compare_pairs(
        [str(V2_RUNS / "eval_core_1.7b_m7_spin_s2026_d2_gsm" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_pf_1.7b_s1_onpolicy_s{s}_gsm" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "17b_pf_s1_onpolicy_vs_v2_core_d2.json"),
    )
    compare_pairs(
        [str(V2_RUNS / "eval_core_1.7b_m7_spin_s2026_d2_gsm" / "predictions.jsonl")] * 3,
        [str(RUNS / f"eval_core_1.7b_vonly_onpolicy_s{s}_d2_gsm" / "predictions.jsonl") for s in (2026, 2027, 2028)],
        str(RUNS / "compare" / "17b_core_vonly_d2_vs_v2_core_d2.json"),
    )
    write_report()
    log("ALL H1 ROSE-SPINLOOP V3 STAGES FINISHED.")


if __name__ == "__main__":
    main()
