"""Shared-disk 3-GPU queue builder and worker for ROSE-SpinLoop experiments."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/data/ibu-bi-ai-share-disk/zk/project/spinloop-rose")
PY = "/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python"
EXP = f"{ROOT}/scripts/run_rose_exp.py"
AGG = f"{ROOT}/scripts/aggregate_rose.py"

M_06B = "/data/ibu-bi-ai-share-disk/zk/model/Qwen3-0.6B"
M_17B = "/data/ibu-bi-ai-share-disk/zk/model/Qwen3-1.7B"
V6_DENSE = "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/runs/v6/dense-sft50k-opd/ckpt-150k.pt"
V6_RESLOOP = "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/runs/v6/res-loop-sft50k-opd/ckpt-150k.pt"

DATA_GSM_TRAIN = f"{ROOT}/data/gsm8k/train.jsonl"
DATA_GSM_TEST = f"{ROOT}/data/gsm8k/test.jsonl"
DATA_D2L_TRAIN = "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v3/train_resp.jsonl"
DATA_D2L_MATH500 = "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v2/math500.jsonl"
DATA_D2L_GSM8K = "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v2/gsm8k.jsonl"


def build_jobs():
    jobs = []

    def add(name, cmd, *, prio=50, machines=("a", "b", "c"), needs=(), est_min=20, timeout_min=180):
        jobs.append({
            "name": name,
            "cmd": cmd,
            "prio": prio,
            "machines": list(machines),
            "needs": list(needs),
            "est_min": est_min,
            "timeout_min": timeout_min,
        })

    # 0. Speed + KV Benchmarks (prio 5)
    for bsz in (1, 8):
        add(
            f"bench-1.7b-b{bsz}",
            f"{PY} {EXP} bench --model {M_17B} --dtype bf16 --batch {bsz} --prompt-tokens 256 --new-tokens 128 --repeats 3 --out {ROOT}/runs/bench_1.7B_b{bsz}.json",
            prio=5, machines=("a", "b"), est_min=3, timeout_min=20,
        )
    add(
        "bench-0.6b-b1",
        f"{PY} {EXP} bench --model {M_06B} --dtype bf16 --batch 1 --prompt-tokens 256 --new-tokens 128 --repeats 3 --out {ROOT}/runs/bench_0.6B_b1.json",
        prio=5, machines=("c", "a", "b"), est_min=2, timeout_min=15,
    )

    # 1. Exact Baselines (prio 10)
    add(
        "eval-0.6b-orig-gsm512",
        f"{PY} {EXP} eval --model {M_06B} --arch core-spin --mode none --depth 1 --dtype bf16 --data {DATA_GSM_TEST} --limit 512 --max-new 256 --batch 32 --overwrite --out {ROOT}/runs/eval_0.6b_orig_gsm512",
        prio=10, machines=("c", "a", "b"), est_min=3, timeout_min=25,
    )
    add(
        "eval-1.7b-raw-m500",
        f"{PY} {EXP} eval --model {M_17B} --arch core-spin --mode none --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_1.7b_raw_m500",
        prio=10, machines=("c", "a", "b"), est_min=12, timeout_min=45,
    )
    add(
        "eval-1.7b-v6dense-m500",
        f"{PY} {EXP} eval --model {M_17B} --init-ckpt {V6_DENSE} --arch core-spin --mode none --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_1.7b_v6dense_m500",
        prio=11, machines=("c", "a", "b"), est_min=12, timeout_min=45,
    )

    # 2. 0.6B GSM8K CoreSpin vs FixedSpin vs NoSpin vs PromptFolded (prio 15 - 35)
    core_06b_arms = [
        ("core-0.6b-m7-spin-s2026", "spin", 10, 17, 2, 4, 15),
        ("core-0.6b-m7-fixed-s2026", "fixed-spin", 10, 17, 2, 4, 22),
        ("core-0.6b-m7-nospin-s2026", "none", 10, 17, 2, 4, 24),
        ("core-0.6b-m14-spin-s2026", "spin", 7, 21, 2, 4, 28),
    ]
    for name, mode, cs, ce, mind, maxd, prio in core_06b_arms:
        out = f"{ROOT}/runs/{name}"
        add(
            f"train-{name}",
            f"{PY} {EXP} train --arch core-spin --model {M_06B} --dtype bf16 --mode {mode} --core-start {cs} --core-end {ce} --min-depth {mind} --max-depth {maxd} --epochs 2 --batch-size 16 --microbatch 4 --lr 5e-4 --seed 2026 --data {DATA_GSM_TRAIN} --overwrite --out {out}",
            prio=prio, machines=("c", "a", "b"), est_min=25, timeout_min=90,
        )
        depths = (1, 2, 3, 4, 6) if "m7-spin" in name else (2, 4)
        for d in depths:
            add(
                f"eval-{name}-d{d}-gsm512",
                f"{PY} {EXP} eval --adapter {out} --depth {d} --dtype bf16 --data {DATA_GSM_TEST} --limit 512 --max-new 256 --batch 32 --overwrite --out {ROOT}/runs/eval_{name}_d{d}_gsm512",
                prio=prio + 1, machines=("c", "a", "b"), needs=[f"{out}/adapter.safetensors"], est_min=4, timeout_min=25,
            )

    # 0.6B PromptFoldedSpin
    pf06 = f"{ROOT}/runs/pf-0.6b-s2026"
    add(
        "train-pf-0.6b-s2026",
        f"{PY} {EXP} train --arch prompt-folded --model {M_06B} --dtype bf16 --epochs 2 --batch-size 16 --microbatch 4 --lr 3e-4 --seed 2026 --data {DATA_GSM_TRAIN} --overwrite --out {pf06}",
        prio=16, machines=("c", "a", "b"), est_min=20, timeout_min=90,
    )
    add(
        "eval-pf-0.6b-s2026-gsm512",
        f"{PY} {EXP} eval --adapter {pf06} --depth 1 --dtype bf16 --data {DATA_GSM_TEST} --limit 512 --max-new 256 --batch 32 --overwrite --out {ROOT}/runs/eval_pf_0.6b_s2026_gsm512",
        prio=17, machines=("c", "a", "b"), needs=[f"{pf06}/adapter.safetensors"], est_min=3, timeout_min=25,
    )

    # 3. 1.7B PromptFoldedSpin (ROSE-style) on MATH-500 + GSM8K (prio 18 - 32)
    pf17_v6 = f"{ROOT}/runs/pf-1.7b-v6-sft-s2026"
    add(
        "train-pf-1.7b-v6-sft-s2026",
        f"{PY} {EXP} train --arch prompt-folded --model {M_17B} --init-ckpt {V6_DENSE} --dtype bf16 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 3e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {pf17_v6}",
        prio=18, machines=("a", "b", "c"), est_min=45, timeout_min=150,
    )
    add(
        "eval-pf-1.7b-v6-sft-m500",
        f"{PY} {EXP} eval --adapter {pf17_v6} --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_pf_1.7b_v6_sft_m500",
        prio=19, machines=("c", "a", "b"), needs=[f"{pf17_v6}/adapter.safetensors"], est_min=12, timeout_min=45,
    )
    add(
        "eval-pf-1.7b-v6-sft-gsm",
        f"{PY} {EXP} eval --adapter {pf17_v6} --depth 1 --dtype bf16 --data {DATA_D2L_GSM8K} --limit 500 --max-new 512 --batch 16 --overwrite --out {ROOT}/runs/eval_pf_1.7b_v6_sft_gsm",
        prio=20, machines=("c", "a", "b"), needs=[f"{pf17_v6}/adapter.safetensors"], est_min=8, timeout_min=35,
    )

    # Distill res-loop d2 (63.0% teacher) into 1-pass PromptFoldedSpin (1x KV, 1x speed)
    pf17_distill = f"{ROOT}/runs/pf-1.7b-v6-distill-s2026"
    add(
        "train-pf-1.7b-v6-distill-s2026",
        f"{PY} {EXP} train --arch prompt-folded --model {M_17B} --init-ckpt {V6_DENSE} --teacher-ckpt {V6_RESLOOP} --teacher-depth 2 --kl-weight 0.5 --dtype bf16 --epochs 1 --max-steps 600 --max-length 1280 --batch-size 16 --microbatch 1 --lr 3e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {pf17_distill}",
        prio=19, machines=("a", "b"), est_min=50, timeout_min=180,
    )
    add(
        "eval-pf-1.7b-v6-distill-m500",
        f"{PY} {EXP} eval --adapter {pf17_distill} --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_pf_1.7b_v6_distill_m500",
        prio=20, machines=("c", "a", "b"), needs=[f"{pf17_distill}/adapter.safetensors"], est_min=12, timeout_min=45,
    )

    # Frozen official Qwen3-1.7B + PromptFoldedSpin
    pf17_raw = f"{ROOT}/runs/pf-1.7b-raw-s2026"
    add(
        "train-pf-1.7b-raw-s2026",
        f"{PY} {EXP} train --arch prompt-folded --model {M_17B} --dtype bf16 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 3e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {pf17_raw}",
        prio=30, machines=("a", "b", "c"), est_min=45, timeout_min=150,
    )
    add(
        "eval-pf-1.7b-raw-m500",
        f"{PY} {EXP} eval --adapter {pf17_raw} --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_pf_1.7b_raw_m500",
        prio=31, machines=("c", "a", "b"), needs=[f"{pf17_raw}/adapter.safetensors"], est_min=12, timeout_min=45,
    )

    # 4. 1.7B CoreSpin (1x Base-KV + m=7 core) on MATH-500 (prio 20 - 40)
    core17_v6 = f"{ROOT}/runs/core-1.7b-v6-m7-s2026"
    add(
        "train-core-1.7b-v6-m7-s2026",
        f"{PY} {EXP} train --arch core-spin --model {M_17B} --init-ckpt {V6_DENSE} --dtype bf16 --mode spin --core-start 10 --core-end 17 --min-depth 2 --max-depth 4 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 5e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {core17_v6}",
        prio=20, machines=("a", "b", "c"), est_min=55, timeout_min=180,
    )
    for d in (1, 2, 4):
        add(
            f"eval-core-1.7b-v6-m7-d{d}-m500",
            f"{PY} {EXP} eval --adapter {core17_v6} --depth {d} --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_core_1.7b_v6_m7_d{d}_m500",
            prio=21, machines=("c", "a", "b"), needs=[f"{core17_v6}/adapter.safetensors"], est_min=16, timeout_min=60,
        )

    core17_distill = f"{ROOT}/runs/core-1.7b-v6-m7-distill-s2026"
    add(
        "train-core-1.7b-v6-m7-distill-s2026",
        f"{PY} {EXP} train --arch core-spin --model {M_17B} --init-ckpt {V6_DENSE} --teacher-ckpt {V6_RESLOOP} --teacher-depth 2 --kl-weight 0.5 --dtype bf16 --mode spin --core-start 10 --core-end 17 --min-depth 2 --max-depth 4 --epochs 1 --max-steps 600 --max-length 1280 --batch-size 16 --microbatch 1 --lr 5e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {core17_distill}",
        prio=25, machines=("a", "b"), est_min=60, timeout_min=180,
    )
    for d in (2, 4):
        add(
            f"eval-core-1.7b-v6-m7-distill-d{d}-m500",
            f"{PY} {EXP} eval --adapter {core17_distill} --depth {d} --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_core_1.7b_v6_m7_distill_d{d}_m500",
            prio=26, machines=("c", "a", "b"), needs=[f"{core17_distill}/adapter.safetensors"], est_min=16, timeout_min=60,
        )

    core17_raw = f"{ROOT}/runs/core-1.7b-raw-m7-s2026"
    add(
        "train-core-1.7b-raw-m7-s2026",
        f"{PY} {EXP} train --arch core-spin --model {M_17B} --dtype bf16 --mode spin --core-start 10 --core-end 17 --min-depth 2 --max-depth 4 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 5e-4 --seed 2026 --data {DATA_D2L_TRAIN} --overwrite --out {core17_raw}",
        prio=32, machines=("a", "b", "c"), est_min=55, timeout_min=180,
    )
    for d in (1, 2, 3, 4):
        add(
            f"eval-core-1.7b-raw-m7-d{d}-m500",
            f"{PY} {EXP} eval --adapter {core17_raw} --depth {d} --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_core_1.7b_raw_m7_d{d}_m500",
            prio=33, machines=("c", "a", "b"), needs=[f"{core17_raw}/adapter.safetensors"], est_min=16, timeout_min=60,
        )

    # 5. Multi-seed replications (prio 50 - 70, run automatically once primary matrix finishes)
    for seed in (2027, 2028):
        out06 = f"{ROOT}/runs/core-0.6b-m7-spin-s{seed}"
        add(
            f"train-core-0.6b-m7-spin-s{seed}",
            f"{PY} {EXP} train --arch core-spin --model {M_06B} --dtype bf16 --mode spin --core-start 10 --core-end 17 --min-depth 2 --max-depth 4 --epochs 2 --batch-size 16 --microbatch 4 --lr 5e-4 --seed {seed} --data {DATA_GSM_TRAIN} --overwrite --out {out06}",
            prio=50, machines=("c", "a", "b"), est_min=25, timeout_min=90,
        )
        for d in (2, 4):
            add(
                f"eval-core-0.6b-m7-spin-s{seed}-d{d}",
                f"{PY} {EXP} eval --adapter {out06} --depth {d} --dtype bf16 --data {DATA_GSM_TEST} --limit 512 --max-new 256 --batch 32 --overwrite --out {ROOT}/runs/eval_core_0.6b_m7_spin_s{seed}_d{d}_gsm512",
                prio=51, machines=("c", "a", "b"), needs=[f"{out06}/adapter.safetensors"], est_min=4, timeout_min=25,
            )

        pf06_s = f"{ROOT}/runs/pf-0.6b-s{seed}"
        add(
            f"train-pf-0.6b-s{seed}",
            f"{PY} {EXP} train --arch prompt-folded --model {M_06B} --dtype bf16 --epochs 2 --batch-size 16 --microbatch 4 --lr 3e-4 --seed {seed} --data {DATA_GSM_TRAIN} --overwrite --out {pf06_s}",
            prio=52, machines=("c", "a", "b"), est_min=20, timeout_min=90,
        )
        add(
            f"eval-pf-0.6b-s{seed}",
            f"{PY} {EXP} eval --adapter {pf06_s} --depth 1 --dtype bf16 --data {DATA_GSM_TEST} --limit 512 --max-new 256 --batch 32 --overwrite --out {ROOT}/runs/eval_pf_0.6b_s{seed}_gsm512",
            prio=53, machines=("c", "a", "b"), needs=[f"{pf06_s}/adapter.safetensors"], est_min=3, timeout_min=25,
        )

    for seed in (2027,):
        pf17_s = f"{ROOT}/runs/pf-1.7b-v6-sft-s{seed}"
        add(
            f"train-pf-1.7b-v6-sft-s{seed}",
            f"{PY} {EXP} train --arch prompt-folded --model {M_17B} --init-ckpt {V6_DENSE} --dtype bf16 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 3e-4 --seed {seed} --data {DATA_D2L_TRAIN} --overwrite --out {pf17_s}",
            prio=60, machines=("a", "b", "c"), est_min=45, timeout_min=150,
        )
        add(
            f"eval-pf-1.7b-v6-sft-s{seed}-m500",
            f"{PY} {EXP} eval --adapter {pf17_s} --depth 1 --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_pf_1.7b_v6_sft_s{seed}_m500",
            prio=61, machines=("c", "a", "b"), needs=[f"{pf17_s}/adapter.safetensors"], est_min=12, timeout_min=45,
        )

        core17_s = f"{ROOT}/runs/core-1.7b-v6-m7-s{seed}"
        add(
            f"train-core-1.7b-v6-m7-s{seed}",
            f"{PY} {EXP} train --arch core-spin --model {M_17B} --init-ckpt {V6_DENSE} --dtype bf16 --mode spin --core-start 10 --core-end 17 --min-depth 2 --max-depth 4 --epochs 1 --max-length 1280 --batch-size 16 --microbatch 2 --lr 5e-4 --seed {seed} --data {DATA_D2L_TRAIN} --overwrite --out {core17_s}",
            prio=62, machines=("a", "b", "c"), est_min=55, timeout_min=180,
        )
        for d in (2, 4):
            add(
                f"eval-core-1.7b-v6-m7-s{seed}-d{d}",
                f"{PY} {EXP} eval --adapter {core17_s} --depth {d} --dtype bf16 --data {DATA_D2L_MATH500} --max-new 1024 --batch 16 --overwrite --out {ROOT}/runs/eval_core_1.7b_v6_m7_s{seed}_d{d}_m500",
                prio=63, machines=("c", "a", "b"), needs=[f"{core17_s}/adapter.safetensors"], est_min=16, timeout_min=60,
            )

    return jobs


def init_queue():
    qdir = ROOT / "queue"
    for sub in ("pending", "running", "done", "failed", "locks", "logs"):
        (qdir / sub).mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    created = 0
    for j in jobs:
        name = j["name"]
        if any((qdir / s / f"{name}.json").exists() for s in ("pending", "running", "done")):
            continue
        # Remove failed marker if re-initializing
        fp = qdir / "failed" / f"{name}.json"
        if fp.exists():
            fp.unlink()
        (qdir / "pending" / f"{name}.json").write_text(json.dumps(j, indent=2) + "\n", encoding="utf-8")
        created += 1
    print(f"Queue initialized: {len(jobs)} total jobs, {created} newly queued.")


def run_worker(machine, hard_stop):
    qdir = ROOT / "queue"
    stop_ts = datetime.strptime(hard_stop, "%Y-%m-%d %H:%M:%S").timestamp()
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HOME"] = "/data/ibu-bi-ai-share-disk/.cache/huggingface"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    wid = f"{machine}-{os.getpid()}"

    def log(msg):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] [{wid}] {msg}", flush=True)

    log(f"Worker started (hard_stop={hard_stop})")
    while time.time() < stop_ts:
        pending = sorted((qdir / "pending").glob("*.json"))
        running = list((qdir / "running").glob("*.json"))
        if not pending and not running:
            log("ALL_JOBS_COMPLETED -> exiting worker")
            break
        candidates = []
        for p in pending:
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if machine not in j["machines"]:
                continue
            if any(not Path(req).exists() for req in j.get("needs", [])):
                continue
            candidates.append((j["prio"], p.name, p, j))
        candidates.sort(key=lambda x: (x[0], x[1]))

        claimed = None
        for _, _, p, j in candidates:
            lock = qdir / "locks" / f"{j['name']}.lock"
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            try:
                if not p.exists():
                    continue
                run_file = qdir / "running" / p.name
                os.replace(p, run_file)
                claimed = (run_file, j, lock)
                break
            except Exception:
                lock.rmdir()
                continue

        if claimed is None:
            time.sleep(15)
            continue

        run_file, j, lock = claimed
        name = j["name"]
        jlog = qdir / "logs" / f"{name}.log"
        log(f"START {name} prio={j['prio']}")
        t0 = time.time()
        try:
            with jlog.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    ["bash", "-c", j["cmd"]],
                    env=env, stdout=lf, stderr=subprocess.STDOUT,
                    timeout=j["timeout_min"] * 60,
                )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
        except Exception as exc:
            with jlog.open("a", encoding="utf-8") as lf:
                lf.write(f"\nWORKER EXCEPTION: {exc}\n")
            rc = 1
        mins = round((time.time() - t0) / 60, 2)
        j["machine"] = machine
        j["rc"] = rc
        j["minutes"] = mins
        j["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        dest_dir = qdir / ("done" if rc == 0 else "failed")
        (dest_dir / f"{name}.json").write_text(json.dumps(j, indent=2) + "\n", encoding="utf-8")
        if run_file.exists():
            run_file.unlink()
        try:
            lock.rmdir()
        except Exception:
            pass
        log(f"{'DONE' if rc == 0 else 'FAIL'} {name} rc={rc} ({mins} min)")
        subprocess.run([PY, AGG], env=env, capture_output=True)
    subprocess.run([PY, AGG], env=env, capture_output=True)
    log("Worker exiting cleanly.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    w = sub.add_parser("worker")
    w.add_argument("--machine", choices=["a", "b", "c"], required=True)
    w.add_argument("--hard-stop", default="2026-11-22 17:45:00")
    args = ap.parse_args()
    if args.cmd == "init":
        init_queue()
    else:
        run_worker(args.machine, args.hard_stop)


if __name__ == "__main__":
    main()
