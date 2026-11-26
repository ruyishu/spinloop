"""Pre-registered decision rules shared by the orchestrator and the report.

Keeping them in one place guarantees the chain stops on exactly the condition the report
prints, and lets the rules be unit-tested without a GPU.
"""
from pathlib import Path

from common import RUNS, read_json, seed_dirs

DEFAULT_LR = 3e-4
PILOT_ROOTS = {3e-4: RUNS / "pilot" / "seed-2026", 1e-3: RUNS / "pilot-lr1e3" / "seed-2026"}
PRIMARY = "spin-d4-vs-fixed-d4"


def pilot_results(roots=None):
    roots = PILOT_ROOTS if roots is None else roots
    return {lr: read_json(Path(root) / "results.json") for lr, root in roots.items()}


def best_pilot(results, label):
    """Learning rate with the highest accuracy for one group; ties keep the lower rate."""
    best_lr, best = None, None
    for lr in sorted(results):
        row = ((results[lr] or {}).get("groups") or {}).get(label)
        if row and row.get("accuracy") is not None and (best is None or row["accuracy"] > best):
            best_lr, best = lr, row["accuracy"]
    return best_lr, best


def select_lrs(results=None):
    """Rotation and LoRA each get the better of the two pilot learning rates on dev."""
    results = pilot_results() if results is None else results
    spin_lr, _ = best_pilot(results, "spin-d2")
    lora_lr, _ = best_pilot(results, "loop-lora-d2")
    spin_lr = DEFAULT_LR if spin_lr is None else spin_lr
    return {"lr": spin_lr, "lora_lr": spin_lr if lora_lr is None else lora_lr}


def gate_one(results=None):
    """Spin must beat the untouched and the frozen two-pass model and stay within 2 pp of LoRA."""
    results = pilot_results() if results is None else results
    base = (results.get(DEFAULT_LR) or {}).get("groups") or {}
    original, frozen = base.get("original-d1"), base.get("no-rotation-d2")
    lr, spin = best_pilot(results, "spin-d2")
    _, lora = best_pilot(results, "loop-lora-d2")
    _, single = best_pilot(results, "single-spin-d1")
    if not (original and frozen and spin is not None and lora is not None):
        return None
    delta = 100 * (spin - original["accuracy"])
    delta_frozen = 100 * (spin - frozen["accuracy"])
    gap_lora = 100 * (lora - spin)
    return {"spin_lr": lr, "delta_vs_original_pp": round(delta, 2),
            "delta_vs_frozen_pp": round(delta_frozen, 2), "gap_vs_lora_pp": round(gap_lora, 2),
            "gap_vs_single_pp": None if single is None else round(100 * (single - spin), 2),
            "passed": bool(delta >= 2.0 and delta_frozen > 0 and gap_lora <= 2.0)}


def gate_two(core_root=None):
    """Rotation by pass index must beat the constant rotation in every seed and in the pooled interval."""
    core_root = RUNS / "core" if core_root is None else Path(core_root)
    deltas = []
    for directory in sorted(Path(core_root).glob("seed-*")):
        entry = ((read_json(directory / "results.json") or {}).get("comparisons") or {}).get(PRIMARY)
        if entry:
            deltas.append(entry["mean_delta_pp"])
    if not deltas:
        return None
    pooled = ((read_json(Path(core_root) / "pooled.json") or {}).get("comparisons") or {}).get(PRIMARY)
    lower = pooled["bootstrap_95_pp"][0] if pooled else None
    passed = bool(all(value > 0 for value in deltas) and lower is not None and lower > 0)
    return {"seed_deltas_pp": [round(value, 2) for value in deltas], "seeds": len(deltas),
            "pooled_mean_pp": None if not pooled else round(pooled["mean_delta_pp"], 2),
            "pooled_ci_lower_pp": None if lower is None else round(lower, 2),
            "provisional": len(deltas) < 3, "passed": passed}


def completed_seeds(core_root=None):
    return [int(path.name.split("-")[1]) for path in seed_dirs(RUNS / "core" if core_root is None else core_root)]
