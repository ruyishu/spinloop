import json

import pytest

from common import comparison_summary, record_command, reuse_existing, seed_dirs
from gates import PRIMARY, best_pilot, gate_one, gate_two, select_lrs


def groups(**accuracy):
    return {"groups": {label.replace("_", "-"): {"accuracy": value} for label, value in accuracy.items()}}


def pilot(base_original=0.20, frozen=0.10, spin=0.30, lora=0.29, single=0.31, spin_alt=None, lora_alt=None):
    low = groups(original_d1=base_original, no_rotation_d2=frozen, spin_d2=spin, loop_lora_d2=lora,
                 single_spin_d1=single)
    high = groups(spin_d2=spin_alt, loop_lora_d2=lora_alt) if spin_alt is not None else None
    return {3e-4: low, 1e-3: high}


def test_learning_rate_selection_is_per_method_and_ties_keep_the_lower_rate():
    results = pilot(spin=0.30, lora=0.25, spin_alt=0.30, lora_alt=0.28)
    assert select_lrs(results) == {"lr": 3e-4, "lora_lr": 1e-3}
    assert best_pilot(results, "spin-d2") == (3e-4, 0.30)
    assert select_lrs({3e-4: None, 1e-3: None}) == {"lr": 3e-4, "lora_lr": 3e-4}


def test_gate_one_thresholds():
    assert gate_one(pilot(spin=0.30, lora=0.29))["passed"]
    assert not gate_one(pilot(spin=0.21, lora=0.20))["passed"]
    assert not gate_one(pilot(spin=0.30, lora=0.33))["passed"]
    assert not gate_one(pilot(spin=0.30, frozen=0.35))["passed"]
    assert gate_one({3e-4: groups(spin_d2=0.3), 1e-3: None}) is None


def test_gate_one_uses_the_better_learning_rate_for_spin():
    verdict = gate_one(pilot(spin=0.21, lora=0.30, spin_alt=0.30, lora_alt=0.31))
    assert verdict["spin_lr"] == 1e-3 and verdict["passed"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def seed_result(root, seed, delta):
    write(root / f"seed-{seed}" / "results.json",
          {"comparisons": {PRIMARY: {"mean_delta_pp": delta, "bootstrap_95_pp": [delta - 3, delta + 3]}}})


def test_gate_two_needs_every_seed_positive_and_a_positive_pooled_interval(tmp_path):
    assert gate_two(tmp_path) is None
    for seed, delta in ((2026, 2.0), (2027, 1.5), (2028, 3.0)):
        seed_result(tmp_path, seed, delta)
    assert not gate_two(tmp_path)["passed"]  # pooled interval missing
    write(tmp_path / "pooled.json", {"comparisons": {PRIMARY: {"mean_delta_pp": 2.2, "bootstrap_95_pp": [0.4, 4.0]}}})
    verdict = gate_two(tmp_path)
    assert verdict["passed"] and not verdict["provisional"] and verdict["seeds"] == 3
    write(tmp_path / "pooled.json", {"comparisons": {PRIMARY: {"mean_delta_pp": 2.2, "bootstrap_95_pp": [-0.4, 4.0]}}})
    assert not gate_two(tmp_path)["passed"]
    seed_result(tmp_path, 2029, -0.5)
    write(tmp_path / "pooled.json", {"comparisons": {PRIMARY: {"mean_delta_pp": 2.2, "bootstrap_95_pp": [0.4, 4.0]}}})
    assert not gate_two(tmp_path)["passed"]


def test_comparison_summary_keys_have_no_file_prefix(tmp_path):
    write(tmp_path / "compare-spin-d4-vs-fixed-d4.json", {
        "n": 4, "mean_delta_pp": 5.0, "question_bootstrap_95_pp": [1.0, 9.0],
        "pairs": [{"delta_pp": 5.0, "wrong_to_right": 3, "right_to_wrong": 1},
                  {"delta_pp": 4.0, "wrong_to_right": 2, "right_to_wrong": 1}]})
    summary = comparison_summary(tmp_path)
    assert list(summary) == [PRIMARY]
    assert summary[PRIMARY]["seed_deltas_pp"] == [5.0, 4.0]
    assert summary[PRIMARY]["wrong_to_right"] == 5 and summary[PRIMARY]["right_to_wrong"] == 2


def test_reuse_guard_accepts_the_same_command_and_rejects_changes(tmp_path):
    command = ["python", "eval", "--limit", "256"]
    run = tmp_path / "run"
    assert reuse_existing(run, "eval_summary.json", command) is False
    record_command(run, command)
    (run / "eval_summary.json").write_text("{}", encoding="utf-8")
    assert reuse_existing(run, "eval_summary.json", command) is True
    with pytest.raises(RuntimeError, match="different command"):
        reuse_existing(run, "eval_summary.json", ["python", "eval", "--limit", "512"])


def test_reuse_guard_refuses_partial_directories(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "leftover.txt").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="partial run"):
        reuse_existing(run, "train_summary.json", ["train"])


def test_seed_dirs_are_numeric_and_need_a_trained_spin_adapter(tmp_path):
    for seed in (2028, 2026, 2100):
        (tmp_path / f"seed-{seed}" / "spin").mkdir(parents=True)
        (tmp_path / f"seed-{seed}" / "spin" / "adapter.safetensors").write_bytes(b"x")
    (tmp_path / "seed-1" / "spin").mkdir(parents=True)
    assert [path.name for path in seed_dirs(tmp_path)] == ["seed-2026", "seed-2028", "seed-2100"]
