"""Shared paths, environment and subprocess helpers for the experiment drivers.

Every driver runs the repository CLI as a subprocess so a crashed evaluation cannot
leak model state into the next one, and so each invocation is recorded verbatim in
its own log.
"""
import json
import os
import subprocess
from pathlib import Path

PROJECT = Path(os.environ.get(
    "SPINLOOP_PROJECT",
    "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/spinloop",
))
REPO = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("SPINLOOP_PYTHON", "/opt/app/conda/envs/py3.12/bin/python")

MODELS = PROJECT / "models"
DATA = PROJECT / "data"
RUNS = PROJECT / "runs"
LOGS = PROJECT / "logs"
REPORTS = PROJECT / "reports"

MODEL_06 = MODELS / "Qwen3-0.6B"
MODEL_17 = MODELS / "Qwen3-1.7B"
GSM8K = DATA / "gsm8k"
HOPS = DATA / "hops"

# bf16 makes the incremental decode drift from the full-sequence training forward, and the
# recurrent feedback amplifies the drift pass by pass (sdpa and eager alike). All drivers
# therefore pin fp32.
DTYPE = os.environ.get("SPINLOOP_DTYPE", "fp32")


def environment(**extra):
    value = dict(os.environ)
    value["PYTHONPATH"] = str(REPO / "src")
    value["HF_HOME"] = str(PROJECT / "cache" / "hf-home")
    value["PYTHONNOUSERSITE"] = "1"
    value["CUDA_VISIBLE_DEVICES"] = value.get("CUDA_VISIBLE_DEVICES", "0")
    value["TOKENIZERS_PARALLELISM"] = "false"
    value.update({key: str(item) for key, item in extra.items()})
    return value


def run(command, log, check=True):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n$ " + " ".join(str(item) for item in command) + "\n")
        stream.flush()
        proc = subprocess.run([str(item) for item in command], capture_output=True, text=True,
                              env=environment())
        stream.write((proc.stdout or "")[-4000:])
        stream.write((proc.stderr or "")[-4000:])
        stream.flush()
    if check and proc.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(str(item) for item in command)}\n{proc.stderr[-2000:]}")
    return proc


def reuse_existing(directory, marker, command):
    """True when a finished run already holds exactly this command; error if it holds another."""
    directory = Path(directory)
    if not (directory / marker).is_file():
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(f"{directory} has no {marker}; remove the partial run before retrying")
        return False
    if read_json(directory / "command.json") != [str(item) for item in command]:
        raise RuntimeError(f"{directory} was produced by a different command; pick a new directory")
    return True


def record_command(directory, command):
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / "command.json").write_text(
        json.dumps([str(item) for item in command], indent=2) + "\n", encoding="utf-8")


def train(data, out, *, model, extra, log=None, lr=3e-4, seed=2026, batch_size=16, microbatch=8,
          epochs=1, max_length=1024, checkpoint_passes=False, dtype=None):
    out = Path(out)
    command = [PYTHON, "-m", "spinloop.cli", "train", "--model", str(model), "--local-files-only",
               "--dtype", dtype or DTYPE, "--data", str(data), "--out", str(out), "--seed", str(seed),
               "--lr", str(lr), "--batch-size", str(batch_size), "--microbatch", str(microbatch),
               "--epochs", str(epochs), "--max-length", str(max_length), *extra]
    if checkpoint_passes:
        command.append("--checkpoint-passes")
    if reuse_existing(out, "train_summary.json", command):
        print(f"skip existing {out}", flush=True)
        return out
    run(command, log or (out.parent / "train.log"))
    record_command(out, command)
    return out


def evaluate(data, out, *, model, depth, log=None, adapter=None, flags=(), limit=None, batch=16,
             max_new=256, samples=1, temperature=0.0, seed=2026, dtype=None):
    out = Path(out)
    command = [PYTHON, str(REPO / "scripts" / "eval_batched.py"), "--model", str(model),
               "--local-files-only", "--dtype", dtype or DTYPE, "--data", str(data), "--out", str(out),
               "--depth", str(depth), "--max-new", str(max_new), "--seed", str(seed),
               "--batch", str(batch), "--samples", str(samples), "--temperature", str(temperature), *flags]
    if limit:
        command += ["--limit", str(limit)]
    if adapter:
        command += ["--adapter", str(adapter)]
    if reuse_existing(out, "eval_summary.json", command):
        print(f"skip existing {out}", flush=True)
        return out
    run(command, log or (out.parent / "eval.log"))
    record_command(out, command)
    return out


def compare(baselines, variants, out, log=None, force=False):
    """Paired comparison of one or several prediction files; lists pool seeds together."""
    out = Path(out)
    if out.is_file() and not force:
        return out
    baselines = baselines if isinstance(baselines, (list, tuple)) else [baselines]
    variants = variants if isinstance(variants, (list, tuple)) else [variants]
    out.parent.mkdir(parents=True, exist_ok=True)
    run([PYTHON, "-m", "spinloop.cli", "compare", "--baseline", *map(str, baselines),
         "--variant", *map(str, variants), "--out", str(out)], log or (out.parent / "compare.log"))
    return out


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def comparison_summary(root):
    """Every ``compare-*.json`` under ``root`` keyed by ``<variant>-vs-<baseline>`` (no file prefix)."""
    summary = {}
    for path in sorted(Path(root).glob("compare-*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        summary[path.stem.removeprefix("compare-")] = {
            "n": value["n"], "mean_delta_pp": value["mean_delta_pp"],
            "bootstrap_95_pp": value["question_bootstrap_95_pp"],
            "seed_deltas_pp": [pair["delta_pp"] for pair in value["pairs"]],
            "wrong_to_right": sum(pair["wrong_to_right"] for pair in value["pairs"]),
            "right_to_wrong": sum(pair["right_to_wrong"] for pair in value["pairs"]),
        }
    return summary


def seed_dirs(root):
    """Trained seed directories under ``root`` in numeric order."""
    found = [path for path in Path(root).glob("seed-*") if (path / "spin" / "adapter.safetensors").is_file()]
    return sorted(found, key=lambda path: int(path.name.split("-")[1]))


def arm_lr(arm, lr, lora_lr=None):
    return lora_lr if arm == "loop-lora" and lora_lr is not None else lr


def summary_row(path):
    value = read_json(Path(path) / "eval_summary.json")
    if value is None:
        return None
    return {key: value.get(key) for key in
            ("n", "accuracy", "loose_accuracy", "format_rate", "truncation_rate",
             "mean_completion_tokens_per_attempt", "total_seconds", "peak_cuda_bytes")}


def groups_summary(root, labels):
    """Summary row per label, omitting groups that were not evaluated."""
    rows = {label: summary_row(Path(root) / label) for label in labels}
    return {label: row for label, row in rows.items() if row is not None}
