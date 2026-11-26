"""A serial, deadline-bounded queue for the SpinLoop H20 allocation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from budget_report import write_report

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent.parent
PY = sys.executable
DRIVER = str(SCRIPTS / "budget_model.py")
V3 = ROOT / "runs/rose_v3"
RUN = ROOT / "runs/budget_20261124"
MODEL = ROOT / "models/Qwen3-1.7B"
TRAIN = V3 / "data/train_self_1.7b.jsonl"
DATA = {"gsm": ROOT/"data/gsm8k/test.jsonl", "dev": ROOT/"data/gsm8k/dev.jsonl",
        "svamp": ROOT/"data/svamp.jsonl"}
TZ = timezone(timedelta(hours=8))
END = datetime(2026, 11, 24, 12, 0, tzinfo=TZ).timestamp()
# Caps derived from the H20 pilot. Interrupted work is never counted as a result.
RESERVE = 12
SHARED = V3 / "core_1.7b_vonly_onpolicy_s2026"
NO_SPIN = V3 / "core_1.7b_nospin_onpolicy_s2026"
STATE = {}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def status(kind, **kw):
    stamp = datetime.now(TZ).isoformat(timespec="seconds")
    entry = dict(time=stamp, status=kind, **kw)
    print(json.dumps(entry), flush=True)
    with (RUN/"events.jsonl").open("a") as f:
        f.write(json.dumps(entry)+"\n")
    save(RUN/"status.json", entry)


def artifact_ok(path):
    try:
        d = json.loads(path.read_text())
        if path.name == "train_summary.json":
            return (d["steps"] > 0 and (path.parent/"adapter.json").is_file()
                    and (path.parent/"adapter.safetensors").stat().st_size > 0)
        if path.name == "eval_summary.json":
            return d["n"] > 0 and (path.parent/"predictions.jsonl").is_file()
        return bool(d["samples"]) and d["median"]["kv_bytes"] > 0
    except (OSError, ValueError, KeyError):
        return False


class Deadline(Exception):
    pass


def call(name, args, marker, retry=None):
    if artifact_ok(marker):
        return True
    if name in STATE:
        return STATE[name]
    log = RUN/"logs"/(name+".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt, flags in enumerate([args] + ([retry] if retry else []), 1):
        remaining = END - RESERVE - time.time()
        if remaining <= 4:
            raise Deadline()
        cmd = [PY, "-u", DRIVER, *map(str, flags)]
        env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="0")
        # GNU timeout enforces the lease even if the Python controller disappears.
        with log.open("a") as stream:
            proc = subprocess.Popen(["timeout","--signal=TERM","--kill-after=3s",
                                     str(int(remaining))+"s", *cmd], cwd=SCRIPTS.parent,
                                    env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            status("running", job=name, pid=proc.pid, attempt=attempt, command=cmd)
            rc = proc.wait()
        ok = rc == 0 and artifact_ok(marker)
        status("done" if ok else "failed", job=name, rc=rc, artifact=str(marker))
        if ok:
            STATE[name] = True
            break
        if rc in (124,137) and END - time.time() < 30:
            raise Deadline()
        STATE[name] = False
    try:
        write_report(ROOT, RUN)
    except Exception as exc:
        status("report_error", detail=repr(exc))
    return STATE[name]


def checkpoint(name, seed):
    if name == "orig":
        return None
    if seed == 2026 and name == "shared":
        return SHARED
    if seed == 2026 and name == "shared_gate" and artifact_ok(NO_SPIN/"train_summary.json"):
        return NO_SPIN
    return RUN/"models"/f"{name}_s{seed}"


# name -> span, rotation, KV policy, refinement; end is exclusive
SPECS = {
    "shared": (10,17,"spin",True,"classic"),
    "fresh": (10,17,"spin",False,"classic"),
    "fresh_gate": (10,17,"none",False,"classic"),
    "shared_gate": (10,17,"none",True,"classic"),
    "full_gate": (0,28,"none",False,"classic"),
    "full_spin": (0,28,"spin",False,"classic"),
    "full_lora": (0,28,"none",False,"full_lora"),
    "static": (10,17,"spin",True,"static"),
    "attention": (10,17,"spin",True,"attention"),
    "attention_gate": (10,17,"none",True,"attention"),
    "short": (12,15,"spin",True,"classic"),
}


def train(name, seed):
    if name == "orig":
        return True
    start,end,mode,share,variant = SPECS[name]
    out = checkpoint(name,seed)
    lo,hi = (1,1) if name=="static" else (2,4)
    args = ["train","--budget-variant",variant,"--arch","core-spin","--model",MODEL,
            "--core-start",start,"--core-end",end,"--mode",mode,"--rot-targets","v",
            "--init-gate",0.05,"--min-depth",lo,"--max-depth",hi,"--epochs",2,
            "--batch-size",16,"--microbatch",4,"--lr",0.0002,"--anchor-kl",0.25,
            "--dtype","bf16","--seed",seed,"--data",TRAIN,"--overwrite","--out",out]
    if not share:
        args.append("--no-share-kv")
    retry = list(args)
    retry[retry.index("--microbatch")+1] = 1
    retry.append("--checkpoint-passes")
    return call(f"train_{name}_s{seed}",args,out/"train_summary.json",retry)


def evdir(name, seed, d, split):
    if seed==2026 and name in ("shared","shared_gate") and split!="dev":
        old = V3/f"eval_{checkpoint(name,seed).name}_d{d}_{split}"
        if artifact_ok(old/"eval_summary.json"):
            return old
    return RUN/"eval"/f"{name}_s{seed}_d{d}_{split}"


def evaluate(name, seed, d, split):
    out = evdir(name,seed,d,split)
    adapter = checkpoint(name,seed)
    src = ["--adapter",adapter] if adapter else ["--arch","core-spin","--model",MODEL,"--mode","none"]
    return call(f"eval_{name}_s{seed}_d{d}_{split}",
                ["eval",*src,"--depth",d,"--dtype","bf16","--data",DATA[split],
                 "--max-new",256,"--batch",32,"--overwrite","--out",out], out/"eval_summary.json")


def bench(name,seed,d,batch,prompt=256,new=128):
    adapter = checkpoint(name,seed)
    key = f"{name}_s{seed}_d{d}_b{batch}_p{prompt}_g{new}"
    out = RUN/"bench"/(key+".json")
    args = ["measure","--model",MODEL,"--depth",d,"--batch",batch,"--prompt",prompt,
            "--new",new,"--out",out] + (["--adapter",adapter] if adapter else [])
    return call("bench_"+key,args,out)


def matrix(name,seed,d):
    if train(name,seed):
        for batch in (1,8):
            bench(name,seed,d,batch)
        for split in ("gsm","svamp"):
            evaluate(name,seed,d,split)


def dev_choice(name,seed):
    depths = (1,) if name in ("static","orig") else (2,4)
    values = []
    if train(name,seed):
        for d in depths:
            if evaluate(name,seed,d,"dev"):
                summary = json.loads((evdir(name,seed,d,"dev")/"eval_summary.json").read_text())
                values.append((summary["relaxed_accuracy"], -d))
    if len(values) != len(depths):
        return
    best = -max(values)[1]
    selection = RUN/"selection"/f"{name}_s{seed}.json"
    save(selection,dict(name=name,seed=seed,depth=best,
                        dev_scores={str(-d):acc for acc,d in values}))
    matrix(name,seed,best)


def verify_data():
    paths = dict(train=TRAIN,**DATA)
    ids, hashes = {}, {}
    for name,path in paths.items():
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        ids[name] = {r["id"] for r in rows}
        if len(ids[name]) != len(rows):
            raise ValueError("Duplicate IDs in "+name)
        hashes[name] = dict(path=str(path), rows=len(rows),sha256=hashlib.sha256(raw).hexdigest())
    for left in ids:
        for right in ids:
            if left != right and ids[left] & ids[right]:
                raise ValueError(f"Overlap between {left} and {right}")
    save(RUN/"protocol.json", dict(data=hashes,deadline=datetime.fromtimestamp(END,TZ).isoformat(),
         primary_depth=4,primary_seed=2026,primary_control="fresh",candidate="shared",
         secondary_candidate="attention", relevant_full_controls=["full_gate","full_lora","full_spin"],
         thresholds=dict(accuracy_lower_pp=-1,kv_saving_matched_seven_layer_core=0.4,
                         kv_saving_full_stack=0.5,latency_saving=0.3),
         primary_profile=dict(batch=1,prompt=256,new=128),secondary_batch=8,
         selector="dev relaxed accuracy at depth 2,4; smaller depth wins ties",
         driver_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), SCRIPTS/"budget_model.py", SCRIPTS/"budget_report.py",
             SCRIPTS/"run_rose_exp.py", SCRIPTS.parent/"src/spinloop/rose_loop.py"]}))


def schedule():
    seed = 2026
    # Get the central comparison while the trained shared model is already available.
    for name in ("shared","fresh","fresh_gate","attention","full_gate","orig",
                 "shared_gate","static","full_lora","full_spin","attention_gate","short"):
        matrix(name,seed,1 if name in ("static","orig") else 4)
    for name in ("fresh","fresh_gate","shared","attention","full_gate","full_lora","full_spin","short"):
        dev_choice(name,seed)
    for seed in (2027,2028):
        for name in ("shared","fresh","attention","fresh_gate","shared_gate","full_gate"):
            matrix(name,seed,4)
    for prompt,new in ((1024,128),(2048,64),(64,256)):
        for name in ("fresh","shared","attention","full_gate","full_spin","orig"):
            for batch in (1,8):
                if train(name,2026):
                    bench(name,2026,1 if name=="orig" else 4,batch,prompt,new)
    # Spend any remaining allocation on independent replications of the primary contrast.
    seed = 2029
    while time.time() < END - RESERVE - 4:
        for name in ("shared","fresh","attention","fresh_gate"):
            matrix(name,seed,4)
        seed += 1


def argv(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        return []


def handoff(pid):
    legacy = str(SCRIPTS/"run_h1_rose_v3.py")
    if pid and argv(pid):
        stat = Path(f"/proc/{pid}/stat")
        start = stat.read_text().rsplit(")",1)[1].split()[19]
        if argv(pid) != [PY,legacy] or stat.read_text().rsplit(")",1)[1].split()[19]!=start:
            raise RuntimeError(f"PID {pid} is not the identified queue controller")
        os.kill(pid,signal.SIGTERM)
        status("handoff", old_scheduler_pid=pid)
    while True:
        active = []
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            args = argv(path.parent.name)
            if args and args[0]==PY and any(f in args[1:3] for f in (DRIVER,str(SCRIPTS/"run_rose_exp.py"))):
                active.append(path.parent.name)
        if not active:
            return
        if time.time() >= END-RESERVE:
            raise Deadline()
        status("waiting_for_existing_work", pids=active)
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--take-over", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.check:
        verify_data()
        print("validated input IDs and protocol")
        return
    lock = (RUN/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if time.time() >= END-RESERVE:
        return
    verify_data()
    try:
        handoff(args.take_over)
        schedule()
    except Deadline:
        pass
    finally:
        write_report(ROOT, RUN)
    status("allocation_closed")


if __name__ == "__main__":
    main()
