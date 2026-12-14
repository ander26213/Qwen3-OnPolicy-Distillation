"""Compare evaluations only when the dataset, model, and inference settings match."""

import argparse
from pathlib import Path

from .core import read_json, read_jsonl, summarize


def check_comparable(evaluations, predictions):
    keys = ("model_name", "resolved_revision", "data_manifest", "split", "prompt_version",
            "decoding", "device", "dtype", "environment")
    reference = evaluations[0]
    identities = [(row["id"], row["question"], row["gold"]) for row in predictions[0]]
    if len({row[0] for row in identities}) != len(identities):
        raise ValueError("Duplicate evaluation IDs")
    for metadata, rows in zip(evaluations, predictions):
        for key in keys:
            if metadata[key] != reference[key]:
                raise ValueError(f"Evaluations are not comparable: {key} differs")
        if [(row["id"], row["question"], row["gold"]) for row in rows] != identities:
            raise ValueError("Evaluations contain different questions or order")
        if summarize(rows) != metadata["metrics"]:
            raise ValueError("Metrics do not match prediction records")
    baseline = next((item for item in evaluations if item["label"] == "baseline"), None)
    if baseline is None:
        raise ValueError("Include a baseline evaluation")
    for item in evaluations:
        run = item["training"]
        if run and run["max_steps"] != -1:
            print("NOTICE: report includes a step-limited training check, not a full experiment")
    trained = [item["training"] for item in evaluations if item["training"]]
    if len(trained) > 1:
        reference_config = {k: v for k, v in trained[0]["config"].items() if k != "mode"}
        for run in trained[1:]:
            if {k: v for k, v in run["config"].items() if k != "mode"} != reference_config:
                raise ValueError("Training configurations differ beyond supervision mode")
            if run["max_steps"] != trained[0]["max_steps"]:
                raise ValueError("Training step budgets differ")


def make_report(run_dirs, output):
    evaluations = [read_json(path / "metrics.json") for path in run_dirs]
    predictions = [read_jsonl(path / "predictions.jsonl") for path in run_dirs]
    check_comparable(evaluations, predictions)
    ref = evaluations[0]
    baseline_index = next(i for i, item in enumerate(evaluations) if item["label"] == "baseline")
    base_predictions = predictions[baseline_index]
    lines = ["# 数学推理后训练实验报告", "",
             f"数据：`{ref['data_manifest']['source']}`；划分：`{ref['split']}`；"
             f"题数：{ref['metrics']['n']}。", "",
             f"模型：`{ref['model_name']}`；版本：`{ref['resolved_revision']}`。", "",
             "固定非思考模式、提示词与贪心解码。所有模型使用相同生成上限。", ""]
    if ref["data_manifest"]["source"] == "handwritten-demo":
        lines += ["**这是手写演示题的流程检查，不是 GSM8K 结果。**", ""]
    if ref["split"] == "val":
        lines += ["这是验证集结果，可用于开发；最终结论须另跑保留的测试集。", ""]
    if any(item["training"] and item["training"]["max_steps"] != -1 for item in evaluations):
        lines += ["**包含限制训练步数的检查，不能当作完整训练结果。**", ""]
    lines += ["| 实验 | 准确率 | 解析失败率 | 截断率 | 平均生成 token | 平均推理秒数 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in evaluations:
        m = item["metrics"]
        lines.append(f"| {item['label']} | {m['accuracy']:.1%} | {m['parse_failure_rate']:.1%} | "
                     f"{m['truncation_rate']:.1%} | {m['mean_generated_tokens']:.1f} | "
                     f"{m['mean_latency_seconds']:.4f} |")
    lines += ["", "| 训练组 | 每轮输入 token | 每轮监督 token | 训练秒数 | 可训练参数 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for item in evaluations:
        run = item["training"]
        if run:
            lines.append(f"| {item['label']} | {run['input_tokens_per_epoch']} | "
                         f"{run['supervised_tokens_per_epoch']} | {run['training_seconds']:.2f} | "
                         f"{run['trainable_parameters']} |")
    lines += ["", "## 与基线逐题比较", ""]
    for item, rows in zip(evaluations, predictions):
        if item["label"] == "baseline":
            continue
        gains = [row["id"] for base, row in zip(base_predictions, rows)
                 if not base["correct"] and row["correct"]]
        losses = [row["id"] for base, row in zip(base_predictions, rows)
                  if base["correct"] and not row["correct"]]
        lines += [f"- {item['label']}：答对新增 {len(gains)} 题，原先答对但现答错 {len(losses)} 题。",
                  f"  新增答对 ID：{', '.join(gains) or '无'}；退步 ID：{', '.join(losses) or '无'}。"]
    lines += ["", "## 解读边界", "",
              "同样的训练样本数和轮数不代表同样的 token 预算；过程监督通常消耗更多 token。",
              "解析失败也计为答错；只接受最后一行的 `#### 数字`，没有从正文猜答案的回退。",
              "生成 token 数包含终止 token；推理耗时排除模型加载、预热和文本编码。",
              "固定随机种子不保证跨设备完全一致。小验证集、单种子结果不能证明普遍提升。",
              "GSM8K 是公开数据，预训练污染无法由本项目排除。",
              "高截断率时，先在验证集为所有模型统一调高生成上限，再一次性评测测试集。", "",
              "## 原始记录", ""]
    for path in run_dirs:
        lines.append(f"- `{path}`：metrics.json、predictions.jsonl。")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new report path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_report(args.runs, args.output)


if __name__ == "__main__":
    main()
