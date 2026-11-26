"""Sequential orchestrator for the whole validation plan, with the pre-registered gates.

Each stage writes its own artifacts and appends to ``runs/STATUS.json``; rerunning skips
completed work, so a stopped run resumes where it left off. Gates stop the chain unless
``--force`` is given, because later stages only make sense once the earlier claim holds.
The four-pass matrix runs one seed first and only adds the remaining seeds once that seed
shows the rotation schedule ahead of the constant rotation.
"""
import argparse
import json
import subprocess

from common import DATA, PYTHON, REPO, RUNS, environment, read_json, seed_dirs
from gates import PILOT_ROOTS, gate_one, gate_two, select_lrs

STAGES = ("gate", "pilot", "core", "extrap", "svamp", "scale", "hops", "bench", "report")
STATUS = RUNS / "STATUS.json"


def call(script, *arguments):
    command = [PYTHON, str(REPO / "scripts" / script), *[str(item) for item in arguments]]
    print("$ " + " ".join(command), flush=True)
    if subprocess.run(command, cwd=str(REPO), env=environment(), text=True).returncode != 0:
        raise SystemExit(f"{script} failed")


def save(status):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def stop(message, force):
    if force:
        print(f"[forced past] {message}", flush=True)
    else:
        raise SystemExit(message)


def lr_flags():
    chosen = select_lrs()
    return ["--lr", chosen["lr"], "--lora-lr", chosen["lora_lr"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--limit-dev", type=int, default=256, help="Dev questions for the four-pass matrix")
    parser.add_argument("--limit-pilot", type=int, default=512, help="Dev questions for the pilot")
    parser.add_argument("--limit-test", type=int, default=None, help="Cap on test questions; default is all")
    parser.add_argument("--eval-batch", type=int, default=16, help="Batch size for every evaluation")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    status = read_json(STATUS) or {}
    for stage in args.stages:
        print(f"\n===== {stage} =====", flush=True)
        if stage == "gate":
            call("gate.py")
        elif stage == "pilot":
            for lr, root in PILOT_ROOTS.items():
                extra = ["--skip-baselines"] if lr != 3e-4 else []
                call("run_pilot.py", "--lr", lr, "--out", root, "--limit-dev", args.limit_pilot,
                     "--batch", args.eval_batch, *extra)
            status["gate1"], status["lrs"] = gate_one(), select_lrs()
            save(status)
            if not (status["gate1"] and status["gate1"]["passed"]):
                stop(f"gate 1 not passed: {status['gate1']}", args.force)
        elif stage == "core":
            core = ["--limit-dev", args.limit_dev, "--eval-batch", args.eval_batch, *lr_flags()]
            call("run_core.py", "--seeds", args.seeds[0], *core)
            status["gate2_first_seed"] = gate_two()
            save(status)
            first = status["gate2_first_seed"]
            if not (first and first["seed_deltas_pp"][0] > 0):
                stop(f"first seed does not favour the rotation schedule: {first}", args.force)
            if len(args.seeds) > 1:
                call("run_core.py", "--seeds", *args.seeds, *core)
            status["gate2"] = gate_two()
            save(status)
            if not (status["gate2"] and status["gate2"]["passed"]):
                stop(f"gate 2 not passed: {status['gate2']}", args.force)
        elif stage in ("extrap", "svamp"):
            seeds = [str(path) for path in seed_dirs(RUNS / "core")]
            if not seeds:
                raise SystemExit("No trained core seeds; run the core stage first")
            limit = ["--limit", args.limit_test] if args.limit_test else []
            if stage == "extrap":
                call("run_extrap.py", "--checkpoints", *seeds, "--batch", args.eval_batch, *limit)
            elif (DATA / "svamp.jsonl").is_file():
                call("run_extrap.py", "--checkpoints", *seeds, "--data", DATA / "svamp.jsonl",
                     "--out", RUNS / "svamp", "--batch", args.eval_batch, *limit, "--primary-only")
            else:
                print("data/svamp.jsonl is missing; see docs/h1-runbook.md to fetch SVAMP", flush=True)
                continue
        elif stage in ("scale", "hops"):
            call(f"run_{stage}.py", *lr_flags(), *(["--limit-dev", args.limit_dev] if stage == "scale" else []))
        elif stage == "bench":
            first = seed_dirs(RUNS / "core")[0]
            call("run_bench.py", "all", "--checkpoints", first, "--eval-root", first,
                 "--limit", args.limit_dev, "--batch", args.eval_batch)
        elif stage == "report":
            call("aggregate.py")
        status[stage] = "done"
        save(status)
    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
