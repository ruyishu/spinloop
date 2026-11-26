"""Aggregate every run directory into one report and a machine-readable index.

The script only restates measured numbers and applies the pre-registered decision rules
from ``gates.py``; it does not fill in narrative beyond that.
"""
import argparse
import json
import statistics
from pathlib import Path

from common import REPORTS, RUNS, comparison_summary, read_json
from gates import PILOT_ROOTS, PRIMARY, gate_one, gate_two, pilot_results, select_lrs

PILOT_GROUPS = ("original-d1", "no-rotation-d2", "single-spin-d1", "loop-lora-d2", "spin-d2")
CORE_GROUPS = ("original-d1", "no-rotation-d2", "single-spin-d1", "spin-d2", "spin-d3", "spin-d4",
               "fixed-d2", "fixed-d3", "fixed-d4", "loop-lora-d4", "no-feedback-d4")
TEST_GROUPS = ("original-d1", "single-spin-d1", "spin-d2", "spin-d4", "fixed-d4", "loop-lora-d4",
               "spin-d6", "clamped-d6", "fixed-d6", "spin-d8", "clamped-d8", "fixed-d8",
               "constant-at-d4", "reversed-at-d4", "nofeedback-at-d4")
SCALE_GROUPS = ("original-d1", "single-spin-d1", "spin-d2", "spin-d4", "fixed-d4", "loop-lora-d4")
HOPS_GROUPS = ("original-d1", "no-rotation-d2", "single-spin-d1", "spin-d2", "spin-d4", "fixed-d4",
               "loop-lora-d4")


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if value is None else str(value) for value in row) + " |")
    return "\n".join(lines)


def percent(value):
    return None if value is None else f"{100 * value:.1f}"


def accuracy_table(root, groups):
    rows = []
    for label in groups:
        summary = read_json(Path(root) / label / "eval_summary.json")
        if summary is None:
            continue
        rows.append([label, summary["n"], percent(summary["accuracy"]), percent(summary["loose_accuracy"]),
                     percent(summary["format_rate"]), percent(summary["truncation_rate"]),
                     f"{summary['mean_completion_tokens_per_attempt']:.0f}",
                     f"{summary['total_seconds']:.0f}"])
    return table(["组别", "题数", "严格准确率%", "宽松准确率%", "格式率%", "截断率%", "平均生成长度", "评测秒"],
                 rows)


def comparison_table(summary):
    rows = []
    for name, value in summary.items():
        low, high = value["bootstrap_95_pp"]
        rows.append([name, value["n"], f"{value['mean_delta_pp']:+.1f}", f"[{low:+.1f}, {high:+.1f}]",
                     ", ".join(f"{delta:+.1f}" for delta in value["seed_deltas_pp"]),
                     value["wrong_to_right"], value["right_to_wrong"]])
    return table(["比较（右−左）", "题数", "Δ准确率 pp", "95% 区间", "逐种子 Δ", "错→对", "对→错"], rows)


def seed_spread(core_root, name):
    values = []
    for path in sorted(Path(core_root).glob("seed-*/results.json")):
        entry = ((read_json(path) or {}).get("comparisons") or {}).get(name)
        if entry:
            values.append(entry["mean_delta_pp"])
    if not values:
        return None
    return {"mean": statistics.mean(values), "values": values,
            "stdev": statistics.stdev(values) if len(values) > 1 else None}


def section_gate(parts):
    gate = read_json(RUNS / "gate" / "gate_report.json")
    parts += ["## 0. 工程闸门", ""]
    if not gate:
        return parts + ["- 未运行。", ""]
    parts.append(f"- 全部通过: **{gate['passed']}**；检查项: {json.dumps(gate['checks'], ensure_ascii=False)}")
    parts.append(f"- 首圈逐元素一致: {gate['first_pass']['exact']}；零旋转逐元素一致: {gate['zero_rotation']['exact']}")
    parts.append(f"- 缓存 top-1 一致率: { {key: value['top1_agreement'] for key, value in gate['cache_parity'].items()} }")
    parts.append(f"- 左填充批量 vs 单条 logits 最大误差: "
                 f"{ {key: round(value['max_error'], 6) for key, value in gate.get('padding_parity', {}).items()} }")
    if "eval_parity" in gate:
        parts.append(f"- 批量与单题评测文本一致: {gate['eval_parity']['same_text']}/{gate['eval_parity']['questions']}")
    parts.append(f"- 可训练参数 {gate['training']['trainable_parameters']}，主干不变: "
                 f"{gate['training']['backbone_unchanged']}")
    return parts + [""]


def section_pilot(parts):
    results = pilot_results()
    parts += ["## 1. 第一批：0.6B 两圈五组（dev）", ""]
    if not any(results.values()):
        return parts + ["- 未运行。", ""]
    for lr, root in PILOT_ROOTS.items():
        if results.get(lr):
            parts += [f"### 学习率 {lr}（dev 前 {results[lr]['limit_dev']} 题）", "",
                      accuracy_table(root, PILOT_GROUPS), "", comparison_table(results[lr]["comparisons"]), ""]
    return parts


def section_core(parts):
    core_root = RUNS / "core"
    parts += ["## 2. 第二批：四圈核心矩阵（dev）", ""]
    seed_files = sorted(core_root.glob("seed-*/results.json"))
    if not seed_files:
        return parts + ["- 未运行。", ""]
    for path in seed_files:
        value = read_json(path)
        parts += [f"### 种子 {value['seed']}（学习率 {value['lr']}，LoRA {value['lora_lr']}）", "",
                  accuracy_table(path.parent, CORE_GROUPS), "", comparison_table(value["comparisons"]), ""]
    rows = []
    for name in ("spin-d4-vs-fixed-d4", "spin-d4-vs-loop-lora-d4", "spin-d4-vs-no-feedback-d4",
                 "spin-d4-vs-original-d1", "spin-d2-vs-original-d1", "spin-d4-vs-single-spin-d1"):
        spread = seed_spread(core_root, name)
        if spread:
            rows.append([name, f"{spread['mean']:+.1f}",
                         f"{spread['stdev']:.1f}" if spread["stdev"] is not None else "—",
                         ", ".join(f"{item:+.1f}" for item in spread["values"])])
    parts += ["### 跨种子", "", table(["比较", "种子均值 pp", "种子间标准差", "逐种子"], rows), ""]
    pooled = comparison_summary(core_root / "pooled")
    if pooled:
        parts += ["### 池化（同题跨种子配对 bootstrap）", "", comparison_table(pooled), ""]
    return parts


def section_heldout(parts, title, root):
    parts += [title, ""]
    result = read_json(Path(root) / "results.json")
    if not result:
        return parts + ["- 未运行。", ""]
    parts += ["### 共享基线", "", accuracy_table(Path(root) / "shared", ("original-d1",)), ""]
    for name in result["seeds"]:
        parts += [f"### {name}", "", accuracy_table(Path(root) / name, TEST_GROUPS), ""]
        if result["seeds"][name]["comparisons"]:
            parts += [comparison_table(result["seeds"][name]["comparisons"]), ""]
    if result["pooled"]:
        parts += ["### 池化", "", comparison_table(result["pooled"]), ""]
    return parts


def section_scale(parts):
    root = RUNS / "scale-1.7b" / "seed-2026"
    parts += ["## 4. 1.7B 复现（dev）", ""]
    result = read_json(root / "results.json")
    if not result:
        return parts + ["- 未运行。", ""]
    return parts + [accuracy_table(root, SCALE_GROUPS), "", comparison_table(result["comparisons"]), ""]


def section_hops(parts):
    root = RUNS / "hops" / "seed-2026"
    parts += ["## 6. 多跳查表任务", ""]
    result = read_json(root / "results.json")
    if not result:
        return parts + ["- 未运行。", ""]
    for split in ("dev", "test"):
        parts += [f"### {split}", "", accuracy_table(root / split, HOPS_GROUPS), ""]
        rows = []
        for label, by_hop in result[split]["accuracy_by_hop"].items():
            if by_hop:
                rows.append([label] + [percent(by_hop.get(str(hop))) for hop in range(1, 9)])
        parts += [table(["组别"] + [f"{hop} 跳" for hop in range(1, 9)], rows), ""]
    return parts


def section_compute(parts):
    parts += ["## 7. 算力账单", ""]
    latency = read_json(RUNS / "bench" / "latency.json")
    budget = read_json(RUNS / "bench" / "budget.json")
    if latency:
        rows = [[label, f"{1000 * value['median_prefill_seconds']:.1f}",
                 f"{1000 * value['median_decode_seconds']:.1f}", f"{value['peak_cuda_bytes'] / 2 ** 30:.2f}"]
                for label, value in latency.items()]
        parts += [table(["组别", "prefill ms（256 token）", "解码 ms（64 token）", "峰值显存 GiB"], rows), ""]
    if budget:
        parts.append(f"- 等算力采样数: {budget['matched_samples']}；单题秒数: "
                     f"{ {key: round(value, 2) for key, value in budget['seconds_per_question'].items()} }")
        if budget.get("comparison"):
            low, high = budget["comparison"]["question_bootstrap_95_pp"]
            parts.append(f"- 多采样单圈 vs 四圈 Spin（右−左）: {budget['comparison']['mean_delta_pp']:+.1f} pp，"
                         f"95% 区间 [{low:+.1f}, {high:+.1f}]")
        parts.append("")
    if not latency and not budget:
        parts += ["- 未运行。", ""]
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPORTS / "REPORT.md"))
    args = parser.parse_args()

    verdict = {"gate1": gate_one(), "learning_rates": select_lrs(), "gate2": gate_two()}
    parts = ["# SpinLoop 实验报告", "", "## TL;DR", ""]
    parts += [f"- {key}: {json.dumps(value, ensure_ascii=False)}" for key, value in verdict.items()]
    pooled = ((read_json(RUNS / "test" / "results.json") or {}).get("pooled") or {}).get(PRIMARY)
    if pooled:
        parts.append(f"- 测试集主比较 {PRIMARY}: {pooled['mean_delta_pp']:+.1f} pp，95% 区间 {pooled['bootstrap_95_pp']}")
    parts.append("")

    section_gate(parts)
    section_pilot(parts)
    section_core(parts)
    section_heldout(parts, "## 3. 第三批：测试集、外推与干预", RUNS / "test")
    section_scale(parts)
    section_heldout(parts, "## 5. SVAMP 迁移（零调参）", RUNS / "svamp")
    section_hops(parts)
    section_compute(parts)
    parts += ["## 8. 口径说明", "",
              "- 训练与评测统一 fp32：bf16 下增量缓存解码与整段前向会漂移，漂移被逐圈回接放大，"
              "上游 verify 在 bf16 下即不通过；是否一致以工程闸门中的实测数字为准。",
              "- 评测使用批量左填充解码，并显式传入 position_ids；批量与单题评测的一致性见第 0 节实测。",
              "- 所有比较为同题配对 bootstrap（5000 次重采样），区间只反映题目抽样不确定性；正值表示右侧更好。"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    index = {"verdict": verdict, "pilot": pilot_results(),
             "core": [read_json(path) for path in sorted((RUNS / "core").glob("seed-*/results.json"))],
             "core_pooled": read_json(RUNS / "core" / "pooled.json"),
             "test": read_json(RUNS / "test" / "results.json"), "svamp": read_json(RUNS / "svamp" / "results.json"),
             "scale": read_json(RUNS / "scale-1.7b" / "seed-2026" / "results.json"),
             "hops": read_json(RUNS / "hops" / "seed-2026" / "results.json"),
             "latency": read_json(RUNS / "bench" / "latency.json"),
             "budget": read_json(RUNS / "bench" / "budget.json")}
    (out.parent / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
