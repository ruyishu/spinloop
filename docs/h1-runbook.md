# H1 运行手册（单卡 H20 96G）

本手册说明如何在一台只有内网通道的 H20 上把 SpinLoop 的验证全流程跑完。所有路径都在项目的
`q38/spinloop/` 下，与相邻的 LoopInfer 项目互不影响。

## 1. 机器与目录

| 项 | 值 |
|---|---|
| 机器 | pod `ocp321prodhqticpl-tr029215`，1× H20 96G，CUDA 12.8 |
| 项目根 | `/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/spinloop` |
| 解释器 | `/opt/app/conda/envs/py3.12/bin/python`（torch 2.9.1+cu128、transformers 4.57.1、datasets 3.6.0） |
| 模型 | `models/Qwen3-0.6B`、`models/Qwen3-1.7B`（本地目录，`--local-files-only`） |
| 数据 | `data/gsm8k/{pilot,dev,train,test}.jsonl`、`data/hops/{train,dev,test}.jsonl` |
| 产物 | `runs/`、`reports/`、`logs/` |

`conda` 的 `bin/` 只读，因此统一用 `python -m spinloop.cli`，不安装控制台入口。
`HF_HOME` 指向项目内的 `cache/hf-home`，公共缓存目录不可写。

## 2. 首次准备

```bash
ROOT=/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/spinloop
PY=/opt/app/conda/envs/py3.12/bin/python
export PYTHONPATH=$ROOT/repo/src HF_HOME=$ROOT/cache/hf-home HF_ENDPOINT=$HF_ENDPOINT
cd $ROOT/repo && $PY -m pytest -q        # 9 项离线单测
```

模型与数据在镜像上都能取到：`$HF_ENDPOINT` 是内网的 Hugging Face 代理，模型走裸路径，
数据集要加 `datasets/` 前缀且文件名在 `main/` 下。例如

```bash
curl -f -o data/raw/train.parquet \
  "$HF_ENDPOINT/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
```

转成 JSONL 后固定划分（dev 512 先切出，pilot 取 train 剩下部分的前 2048 题）：

```bash
$PY -m spinloop.cli prepare-gsm8k --out data/gsm8k \
  --train-jsonl data/raw/gsm8k_train.jsonl --test-jsonl data/raw/gsm8k_test.jsonl --seed 2026
$PY -m spinloop.cli prepare-hops --out data/hops --seed 2026
```

> GSM8K 的官方 test 只能在配置冻结后使用；`dev` 全程不参与训练。

## 3. 数值口径：统一 fp32

bf16 下，增量缓存解码与整段前向的结果会漂移，漂移沿「上一圈残差回接」逐圈放大。
在一条 48 token 前缀上实测，depth 4 的 top-1 一致率只有 0.15–0.33，fp32 则是 1.00；
`sdpa` 与 `eager` 注意力表现相同，所以原因不是某个注意力内核，而是 bf16 舍入对不同矩阵形状不同。
训练用整段前向、评测用增量解码，两者必须是同一个函数，否则测到的是数值噪声而不是方法差异。

fp32 的代价要分开看：单条解码几乎无差（0.6B，23.6 vs 22.4 tok/s），但 microbatch 8 的训练
步比 bf16 慢约 2.3 倍（0.53 s vs 0.23 s）。因此**训练、评测、bench 全部 fp32**，时间预算按
fp32 估。1.7B 若显存吃紧，先降 `--microbatch` 并打开 `--checkpoint-passes`，而不是切 bf16。

## 4. 工程闸门

```bash
$PY scripts/gate.py --model $ROOT/models/Qwen3-0.6B
```

检查项与通过条件：

| 检查 | 条件 |
|---|---|
| 首圈与原模型 | logits 逐元素相等 |
| 零旋转等价 | A=0 时两圈 Spin 与无旋转两圈逐元素相等 |
| 缓存一致性 | depth 1/2/4 的 top-1 一致率 = 1.0 |
| 旋转代数 | 正交性、R²、R³ 误差 < 1e-5 |
| 梯度与主干 | 梯度有限非零、训练后主干哈希不变、参数数 = 430,080（多圈组含桥则为 462,848） |
| 左填充不变性 | 批量左填充与单条逐个运行的下一 token logits 最大误差 < 1e-2、有限、top-1 全一致（depth 1/2，含随机旋转） |
| 评测器一致性 | 深度 1 上批量与单题评测的生成文本一致率 ≥ 90%（不比解析后的答案，未训练模型的答案多为空） |

结果写入 `runs/gate/gate_report.json`，任何一项失败则后续阶段不应启动。

`gate.py` 只能在 GPU 机器上跑；左填充不变性与位置编号的逻辑另有 CPU 单测（`tests/test_batched.py`）覆盖。

## 5. 阶段与命令
| 阶段 | 命令 | 产物 |
|---|---|---|
| 第一批 | `$PY scripts/run_pilot.py --lr 3e-4`，再 `--lr 1e-3 --out runs/pilot-lr1e3/seed-2026 --skip-baselines` | `runs/pilot*/seed-2026/` |
| 第二批 | `$PY scripts/run_core.py --seeds 2026 --lr <选定> --lora-lr <选定>`，过关后追加 `2027 2028` | `runs/core/seed-*/`、`runs/core/pooled.json` |
| 测试集与外推 | `$PY scripts/run_extrap.py --checkpoints runs/core/seed-2026 runs/core/seed-2027 runs/core/seed-2028` | `runs/test/` |
| SVAMP 迁移 | 同上，加 `--data data/svamp.jsonl --out runs/svamp --primary-only` | `runs/svamp/` |
| 1.7B 复现 | `$PY scripts/run_scale.py --lr <选定> --lora-lr <选定>` | `runs/scale-1.7b/` |
| 多跳任务 | `$PY scripts/run_hops.py --lr <选定> --lora-lr <选定>` | `runs/hops/` |
| 算力账单 | `$PY scripts/run_bench.py all --checkpoints runs/core/seed-2026 --eval-root runs/core/seed-2026` | `runs/bench/` |
| 汇总 | `$PY scripts/aggregate.py` | `reports/REPORT.md` |

一次跑完整条链（带闸门，失败即停）：

```bash
$PY scripts/run_all.py --seeds 2026 2027 2028
```

`run_all.py` 的顺序和闸门：

1. 两档学习率的第一批跑完后，按 dev 准确率为旋转和 LoRA **各自**选更好的学习率（持平取较低者），后续阶段都用这组选择。
2. 闸门 1：Spin 比原模型高 ≥ 2 pp，且高于冻结两圈，且与 LoRA 的差距 ≤ 2 pp。
3. 四圈矩阵先只跑第一个种子；该种子里 `spin-d4` 不高于 `fixed-d4` 就停，否则再补其余种子。
4. 闸门 2：每个种子的差值都为正，且池化后 95% 区间下界 > 0。

**输出目录与重跑**：脚本会记录每次运行的完整命令，同目录下命令不同直接报错，而不是悄悄沿用旧结果。
想换题数、学习率等设置，请换一个输出根目录。第一次正式跑之前要删掉早先试跑留下的
`runs/pilot`、`runs/parity`（它们没有命令记录，会被判为「命令不同」）。

**SVAMP**：`SVAMP.json` 在 GitHub 上，H1 取不到。在本机下载后传到 H1 的 `data/raw/`，再转换：

```bash
curl -L -o SVAMP.json https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json
$PY -m spinloop.cli prepare-svamp --input data/raw/SVAMP.json --out data/svamp.jsonl
```

没有 `data/svamp.jsonl` 时 `run_all.py` 会跳过该阶段并提示。

## 6. 后台运行

笔记本通道里的子进程属于 kernel 的进程组，单元格中断会把训练一起杀掉。用 `launch.py` 起
独立会话：

```bash
$PY scripts/launch.py run_all.py --seeds 2026 2027 2028
tail -f logs/run_all.log
```

## 7. 时间与显存参考（0.6B，H20）

实测：fp32、microbatch 8 的训练步在 depth 2 约 0.53 s/批（每个更新 2 批）；批量评测 batch 8 跑
32 题 46 s（约 179 tok/s），单题评测同样 32 题 312 s。下表是据此的**估算**，尚未在整条链上实测：

| 阶段 | 训练 | 评测 |
|---|---|---|
| 第一批（两档学习率，各 3 个训练臂） | 约 5–10 min/档 | dev 512 题，每组约 10–15 min；第一档 5 组、第二档 3 组 |
| 第二批（5 臂） | 约 10 min/臂/种子（depth 2–4） | dev 256 题，11 组，约 1 h/种子 |
| 测试集（1319 题） | — | d4 约 25–30 min/组，d6/d8 更长；每种子 5 组主矩阵 |
| 多跳任务 | 约 5 min/臂 | 答案很短，全量 dev/test 各约几分钟 |
| 1.7B | 待实测（microbatch 2 + checkpoint） | 待实测 |

## 8. 常见坑

- **远端路径被改写**：从 Windows Git Bash 传 `/data/...` 参数会被 MSYS 转成 `C:/Program Files/Git/data/...`，调用前设 `MSYS_NO_PATHCONV=1`。
- **公共缓存只读**：`HF_HOME` 必须指向项目内目录，否则 `snapshot_download` 写 refs 时报权限错误（下载本身会成功，但下次解析失败）。
- **外网不可直连**：GitHub/HF 直连超时；模型与数据集都走 `$HF_ENDPOINT`，pip 走内网 index。
- **通道单次调用有时限**：超过约 10 分钟的调用会被断开，长任务一律后台 + 轮询日志。
- **不要在同一个输出目录重跑**：`train`/`eval` 会拒绝已存在的目录，这正好避免新旧结果混在一起。

## 9. 回接接口与实测结论（2026-11-20）

原始回接 `x = e + alpha * (RMS(e)/RMS(h_k)) * h_k` 在 `alpha = 1` 时把第 28 层残差原样叠回第 0 层，
冻结的 Qwen3 直接分布外崩塌：dev 512 上冻结两圈 **0.0%**（99.8% 截断、输出乱码）。扫参实测
（dev 128，冻结模型）：`alpha` 0.00 / 0.05 / 0.10 / 0.20 / 0.40 对应 46.1 / 43.8 / 43.8 / 22.7 / 0.8%，
`post-norm` 残差整体更差；同预算训练下 `alpha = 1` 即使把训练量放大 10 倍也只有 38.7%。

因此回接改为零初始化低秩桥（`--bridge-rank 16`，2 × 16 × 1024 = 32,768 参数，所有多圈组共用）：
`x = e + alpha * RMS(e) * Bridge(RMSNorm(h_k))`。桥的 `up` 零初始化，训练第 0 步严格等于单圈，
评测时只由最后一圈出 `lm_head`。`--bridge-rank 0` 可复现原始形式。

0.6B、单种子 2026、6,961 题 1 epoch（435 步）、lr 1e-3 的实测：

| 组别 | dev 256 | 测试集 512 |
|---|---:|---:|
| original-d1 | 46.1 | 41.8 |
| single-spin-d1 | 49.6 | 42.6 |
| spin-d2 | **52.7** | **45.3** |
| fixed-d2 | 48.1 | — |
| spin-d3 / spin-d4 | 43.8 / 33.2 | — / 33.4 |
| fixed-d3 / fixed-d4 | 47.7 / 47.7 | — / 42.2 |
| loop-lora-d4 | 42.2 | 39.5 |
| no-feedback-d4 | 34.0 | — |

- 两圈旋转在 dev 上比原模型 +6.6 pp、比单圈 +3.1 pp、比固定旋转 +4.6 pp；测试集上 `spin-d2` 比原模型
  **+3.5 pp**（95% 区间 [-1.4, 8.6]，同题配对 91 对 73 翻转）。
- 圈数 ≥ 3 时按圈旋转（R², R³）明显退化，而固定旋转保持平稳，说明"把圈号编码进旋转角"在 3–4 圈
  不成立；`spin-d4` 比 `fixed-d4` 低 8.8 pp（测试集，区间 [-12.7, -4.7]）。
- 每条额外圈数都是一次完整主干前向：单卡 fp32 batch 1 解码 64 token 为 d1 1.19 s、d2 2.67 s、
  d4 5.62 s、d6 8.55 s；等算力下四圈 Spin 反而比四采样单圈低 20.7 pp。
