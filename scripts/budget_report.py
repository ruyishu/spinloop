"""Build an atomic report from completed evaluations and isolated checkpoint benchmarks."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

import numpy as np


def read(path):
    return json.loads(path.read_text())


def paired(left, right):
    def scores(directory):
        rows = [json.loads(s) for s in (directory/"predictions.jsonl").read_text().splitlines()]
        values = {r["id"]: (bool(r["relaxed_correct"]), r["target"]) for r in rows}
        if None in values or len(values)!=len(rows):
            raise ValueError("ambiguous question IDs")
        return values
    a,b = scores(left),scores(right)
    if a.keys()!=b.keys() or any(a[k][1]!=b[k][1] for k in a):
        raise ValueError("mismatched questions or targets")
    n=len(a)
    wins=sum(b[k][0] and not a[k][0] for k in a)
    losses=sum(a[k][0] and not b[k][0] for k in a)
    # Sampling the three possible paired differences is exactly a question bootstrap.
    counts=np.random.default_rng(2026).multinomial(n,[wins/n,losses/n,(n-wins-losses)/n],size=10000)
    ci=np.quantile((counts[:,0]-counts[:,1])*100/n,[.025,.975]).tolist()
    return dict(n=n,delta=100*(wins-losses)/n,lo=ci[0],hi=ci[1],wins=wins,losses=losses)


def write_report(root,run):
    v3=root/"runs/rose_v3"
    ev={}
    for p in (run/"eval").glob("*/eval_summary.json"):
        m=re.fullmatch(r"(.+)_s(\d+)_d(\d+)_(gsm|svamp|dev)",p.parent.name)
        if m:
            ev[(m[1],int(m[2]),int(m[3]),m[4])]=p
    for name,old in (("shared","vonly"),("shared_gate","nospin")):
        for d in (2,3,4):
            for data in ("gsm","svamp"):
                p=v3/f"eval_core_1.7b_{old}_onpolicy_s2026_d{d}_{data}/eval_summary.json"
                if p.exists():
                    ev.setdefault((name,2026,d,data),p)
    bm={}
    for p in (run/"bench").glob("*.json"):
        m=re.fullmatch(r"(.+)_s(\d+)_d(\d+)_b(\d+)_p(\d+)_g(\d+)",p.stem)
        if m:
            bm[(m[1],*map(int,m.groups()[1:]))]=read(p)["median"]
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    lines=["# SpinLoop 单卡 H20 实验", "", f"更新于 {now}。北京时间 2026-11-24 12:00 交卡。",
           "", "主比较为 7 层重复四圈的 fresh 与 shared。两者都训练 V 旋转，均使用相同门控、数据、训练预算。"
           " full_gate、full_spin 和原仓库的 full_lora 额外衡量 28 层重复四圈的代价。attention 仅在额外圈略过 MLP。",
           "", "各比较均以 control 为分母。预设门槛为两套题各自的配对 95% 区间下界至少 −1 个百分点，"
           "固定长度 b1 的 KV 相对 7 层独立缓存减少至少 40%（四圈理论值 42.86%），相对 28 层独立缓存减少至少 50%，总延迟至少减少 30%。"
           "b8、真实题耗时、严格格式正确率另列。各已完成 seed 单独报告。",
           "", "## 已有对照", "",
           "| 对照 → 变体 | seed | 深度 | 数据 | Δ acc (pp) | 配对 95% CI | 改对 / 改错 | KV 节省 b1 | 延迟节省 b1 |",
           "|---|---:|---|---|---:|---|---|---:|---:|"]
    seeds=sorted({k[1] for k in ev})
    comparisons=[]
    paths=list((run/"selection").glob("*.json"))
    select={(s["name"],s["seed"]):s["depth"] for s in map(read,paths)}
    for seed in seeds:
        pairs=[("fresh","shared",4,4),("fresh_gate","shared",4,4),("shared_gate","shared",4,4),
               ("full_gate","shared",4,4),("full_spin","shared",4,4),("full_lora","shared",4,4),("fresh","attention",4,4),
               ("full_gate","attention",4,4),("shared","attention",4,4),("attention_gate","attention",4,4),
               ("fresh","short",4,4),("orig","full_gate",1,4),("static","full_gate",1,4),
               ("static","shared",1,4),("orig","shared",1,4),("full_lora","attention",4,4),
               ("orig","full_lora",1,4),("static","full_lora",1,4)]
        for ref in ("fresh","fresh_gate","full_gate","full_spin","full_lora"):
            for method in ("shared","attention","short"):
                if (ref,seed) in select and (method,seed) in select:
                    pairs.append((ref,method,select[ref,seed],select[method,seed]))
        for ref,method,dr,dm in dict.fromkeys(pairs):
            a=bm.get((ref,seed,dr,1,256,128))
            b=bm.get((method,seed,dm,1,256,128))
            kv=1-b["kv_bytes"]/a["kv_bytes"] if a and b else None
            lat=1-b["total_ms"]/a["total_ms"] if a and b else None
            for data in ("gsm","svamp"):
                l=ev.get((ref,seed,dr,data))
                r=ev.get((method,seed,dm,data))
                if not (l and r):
                    continue
                q=paired(l.parent,r.parent)
                q.update(control=ref,variant=method,seed=seed,control_depth=dr,depth=dm,data=data,
                         kv_saving=kv,latency_saving=lat,
                         meets_split_thresholds=(q["lo"]>=-1 and kv>=(.5 if ref.startswith("full_") else .4)
                                                 and lat>=.3) if a and b and ref in
                                                 ("full_gate","full_spin","full_lora","fresh","fresh_gate") else None)
                comparisons.append(q)
                pct=lambda x:"待测" if x is None else f"{x:.1%}"
                lines.append(f"| {ref} → {method} | {seed} | {dr}/{dm} | {data} | {q['delta']:+.2f} | "
                             f"[{q['lo']:+.2f}, {q['hi']:+.2f}] | {q['wins']} / {q['losses']} | {pct(kv)} | {pct(lat)} |")
    lines+=["", "## 固定长度实测", "", "| 模型 | seed | 圈 | batch | 输入/输出 | 首 token ms | 解码 ms | 总 ms | KV MiB | 峰值 GiB |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for (name,seed,d,b,p,g),v in sorted(bm.items()):
        lines.append(f"| {name} | {seed} | {d} | {b} | {p}/{g} | {v['prefill_ms']:.1f} | {v['decode_ms']:.1f} | "
                     f"{v['total_ms']:.1f} | {v['kv_bytes']/2**20:.1f} | {v['peak_bytes']/2**30:.2f} |")
    lines+=["","## 真实题集，greedy，batch 32，最多 256 新 token","",
            "| 模型 | seed | 圈 | 数据 | N | 宽松 | 严格 | 截断 | 平均输出 token | 全集秒 |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for (name,seed,d,data),p in sorted(ev.items()):
        v=read(p)
        lines.append(f"| {name} | {seed} | {d} | {data} | {v['n']} | {v['relaxed_accuracy']:.2%} | "
                     f"{v['accuracy']:.2%} | {v['truncation_rate']:.1%} | {v['mean_tokens']} | {v['wall_seconds']} |")
    lines+=["","缺行表示相应任务尚未产生完整结果。选深度使用 GSM8K dev。"
            "固定长度测试包含旋转准备，一次预热后取五次中位数，原始各次用时保存在 bench/。"]
    for file,data in (("REPORT.md","\n".join(lines)+"\n"),("comparisons.json",json.dumps(comparisons,indent=2))):
        path=run/file
        tmp=path.with_suffix(".tmp")
        tmp.write_text(data)
        tmp.replace(path)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    write_report(root,root/"runs/budget_20261124")
