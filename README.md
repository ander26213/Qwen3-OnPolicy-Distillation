# Qwen3 On-Policy Distillation ｜ 学生轨迹蒸馏能否改善推理？

**固定训练回答 token 总量时，学生轨迹比固定参考解多答对 47 道题。** 在相同的 1,024 道 GSM8K 测试题上，共同 SFT 起点仍多答对 7 道。换成等更新步数对照后，学生轨迹的优势缩小。这里检验的是轨迹选择与预算之间的关系。

## 直接复核

运行 `python evidence/check.py` 即可从 [逐题统计向量](evidence/outcomes.json) 复算下表。只需 Python 3.10 或以上，无需下载模型。每种方法按同一题序记录 0 或 1，1 表示答对。另附每次蒸馏所用的回答长度及每个种子的追加监督预算。数据包不含题面、原始解答、训练权重或密钥。该检查能复核计数与配对差异，不能代替独立训练或从原始文本重新判分。

| GSM8K 测试方法 | 更新步数 | 额外蒸馏 token | 答对 / 1,024 | 严格准确率 |
|---|---:|---:|---:|---:|
| 共同 SFT 起点 | — | 0 | 845 | 82.52% |
| 固定参考轨迹，反向 KL | 2,048 | 188,065 | 791 | 77.25% |
| 学生轨迹，反向 KL，等步数 | 2,048 | 336,045 | 809 | 79.00% |
| 学生轨迹，反向 KL，等 token | 1,174 | 188,065 | 838 | 81.84% |
| 固定参考轨迹，正向 KL | 2,048 | 188,065 | 789 | 77.05% |
| 学生轨迹，正向 KL，等步数 | 2,048 | 342,326 | 798 | 77.93% |

- 等 token 时，学生组独对 78 题，固定组独对 31 题，差值 +4.59 个百分点。按题配对 bootstrap 的 95% 区间为 +2.64 至 +6.54。等步数时为 +1.76 个百分点，区间 −0.29 至 +3.81。种子 42，重采样 3,000 次。两种预算都没有对齐所有训练成本。
- 训练池、验证集、测试集分别含 2,048、256、1,024 道题。按同一顺序取题，等 token 组提前停止。共同起点为 Qwen3-8B 的一轮 LoRA SFT（188,196 个监督 token）。冻结 Qwen3-14B，学生在相同前缀上拟合教师的完整词表分布。教师温度 0.1，学生温度 1，测试用贪心解码，输出上限 256，严格核对最后一行。
- **仅验证集**。等步数学生组截断 45 题，逐题核验原可见前缀一致后，将生成上限增至 512，37 题由错变对，总分由 201/256 变为 238/256。这组结果不并入测试成绩。

## HotpotQA 迁移

在 distractor 设定下，从本任务的 SFT 起点开始训练，回答需给出证据句和短答案。对只找到部分证据的样本追加监督，对照随机加练与常规证据监督。1,024 道独立开发留出题，训练种子 42、43、44。

| 指标 | SFT 起点 | 固定轨迹 | 学生轨迹 | 定点补证据 | 随机加练 | 常规证据监督 |
|---|---:|---:|---:|---:|---:|---:|
| 答案 EM（%） | 62.21 | 47.92 | 51.60 | 59.31 | 59.51 | 59.47 |

后三组在每个种子内对齐监督 token 数。追加监督后答案得分回升，尚无证据表明定点选题优于随机加练。

## 代码与复跑

- [反向与正向 KL](src/gkd.py) · [学生采样与教师打分](tools/run_gkd.py) · [逐题统计](tools/paired_report.py) · [多跳训练](tools/run_hotpot.py) · [评分与证据解析](tools/hotpot_task.py)

### 本地测试

在独立 Python 3.12 环境中先安装与硬件匹配的 PyTorch，再从仓库根目录执行以下命令。最后一行只处理随仓库提供的样例，输出目录需要是新路径。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.prepare --output data/smoke
```

### GSM8K 训练和锁定测试

以下 Bash 命令在同一终端依次运行。先将学生和教师的完整模型分别放入 `models/Qwen3-8B` 与 `models/Qwen3-14B`。学生使用支持 BF16 的 CUDA 设备，冻结教师使用 CPU，需要足够的主机内存。每轮实验使用新的输出根目录，保留其下的目录名供[锁定评测](tools/gsm_locked.py)和配对统计读取。

```bash
set -e
export GKD_MODELS="$PWD/models" GKD_OUTPUTS="$PWD/outputs"
base="$GKD_OUTPUTS/gkd-scale-20261207"
ctrl="$GKD_OUTPUTS/gkd-controls-20261209"
python -m src.prepare --source gsm8k-git --train-size 128 --val-size 32 --test-size 64 --seed 42 --output "$base/pilot"
python tools/prepare_gkd_scale.py --pilot "$base/pilot" --output "$base/data"
python -m src.train --data-dir "$base/data" --config configs/gkd_sft_8b.json \
  --model-name "$GKD_MODELS/Qwen3-8B" --device cuda --output "$base/sft"

args=(paired --student "$GKD_MODELS/Qwen3-8B" --teacher "$GKD_MODELS/Qwen3-14B"
      --sft-run "$base/sft" --data-dir "$base/data" --device cuda --teacher-device cpu
      --teacher-temperature 0.1 --seed 42 --steps 2048 --learning-rate 1e-5
      --max-new-tokens 256 --eval-split val --eval-size 256 --eval-max-new-tokens 256)
python tools/run_gkd.py "${args[@]}" --output "$base/paired-val"
python tools/paired_report.py gsm-baseline --output "$base/baseline.json"
budget=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["training"]["arms"]["fixed_reverse"]["response_tokens"])' "$base/baseline.json")
python tools/run_gkd.py "${args[@]}" --arm on_policy --token-budget "$budget" --output "$ctrl/equal-tokens"
python tools/run_gkd.py "${args[@]}" --kl forward --output "$ctrl/forward-equal-steps"
python tools/paired_report.py gsm-controls --output "$ctrl/validation.json"
python tools/gsm_locked.py
python tools/paired_report.py gsm-final --output "$ctrl/test.json"
```

数据取自固定版本的 [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)，排除 224 道预实验题后重新抽样。上面的等 token 预算从本次固定轨迹训练记录读取，原实验值为 188,065。最终报告的 `validation_cap_check` 只在验证集检查截断。仓库中的 `evidence/check.py --build` 和 `gsm_length_analysis.py` 用于整理原实验归档，常规复跑直接读取 `test.json` 即可。

### HotpotQA 迁移

使用 [HotpotQA distractor](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) 的三个 Parquet 分片，版本和校验值见[数据脚本](tools/prepare_hotpot.py)。以下路径沿用上文的环境变量。

1. 设 `hp="$GKD_OUTPUTS/gkd-hotpot-20261209"`，执行 `python tools/prepare_hotpot.py data/distractor "$hp/frozen"`。将官方 [hotpot_evaluate_v1.py](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) 放入 `$hp/scorer/`，评分时校验 SHA-256。固定教师的缓存还需 `$GKD_MODELS/Qwen3-14B/source_manifest.json`，需记录所用权重的实际版本和文件哈希，避免跨版本复用缓存。
2. 使用 `tools/run_hotpot.py` 先训练共同的 `sft`。在 42、43、44 三个种子下，从相同的 SFT 适配器分别训练 `fixed` 与 `on_policy`。用学生组在 `corrections` 集上生成候选，再从该学生组分别训练 `repair`、`random_extra` 和 `evidence_sft`。
3. 在 `val` 和 `locked_dev` 上分别评估。共同起点结果放在 `$hp/sft/<split>`，其余放在 `$hp/<seed>/<arm>/<split>`，候选放在 `$hp/<seed>/pool/outputs.jsonl`。完整结果可用 `python tools/paired_report.py hotpot-final --output "$hp/final.json"` 汇总。

研究依据为 [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)。本实验改用了 Qwen3 与具体任务配置。研究问题、方案审核和单步复跑由本人参与，批量实验与工程实现使用 AI 辅助。此版本整理已完成的实验，未包含在跑的训练。
