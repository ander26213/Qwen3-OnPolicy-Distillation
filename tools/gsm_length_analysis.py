"""Reconstruct validation-only greedy results from the original cap diagnostics."""
from pathlib import Path

from paired_report import paired_delta
from src.core import load_split, parse_answer, read_jsonl, write_json


ARCHIVE = Path(__file__).resolve().parents[1] / "experiments/gkd_2026-12-09"
ARMS = {"sft": "sft", "fixed_reverse": "fixed", "on_policy_reverse": "on_policy"}


def checked_grade(row, prediction, cap):
    gold = parse_answer(row["answer"])
    parsed = parse_answer(prediction["output"])
    if (row["id"] != prediction["id"] or row["question"] != prediction["question"]
            or gold is None or gold != prediction["gold"] or parsed != prediction["prediction"]
            or (parsed == gold) != prediction["correct"]):
        raise ValueError(f"Invalid question or grade: {row['id']}")
    length = prediction["generated_tokens"]
    if not 0 < length <= cap or (prediction["truncated"] and length != cap):
        raise ValueError(f"Unexpected response length: {row['id']}")


def reconstruct(arm, rows):
    original = read_jsonl(ARCHIVE / "baseline" / f"{ARMS[arm]}_predictions.jsonl")
    extended = read_jsonl(ARCHIVE / "cap-diagnostic-val" / arm / "diagnostic.jsonl")
    truncated = [p["id"] for p in original if p["truncated"]]
    if len(original) != len(rows) or [p["id"] for p in extended] != truncated:
        raise ValueError(f"{arm}: incomplete or reordered replay")
    by_id = {p["id"]: p for p in extended}
    full = []
    for row, before in zip(rows, original):
        checked_grade(row, before, 256)
        after = by_id.get(row["id"], before)
        if before["truncated"]:
            checked_grade(row, after, 512)
            if (not after["same_visible_prefix"] or after["correct_at_256"] != before["correct"]
                    or not after["output"].startswith(before["output"])):
                raise ValueError(f"{arm}: mismatching prefix for {row['id']}")
        full.append(after)
    return original, full


def compare(left, right):
    differences = [int(a["correct"]) - int(b["correct"]) for a, b in zip(left, right)]
    return {**paired_delta(differences), "wins": differences.count(1), "losses": differences.count(-1)}


def summarize_at_cap(predictions, cap):
    # Intermediate caps lack raw prefixes. Count only terminated correct answers
    # for the lower bound and allow every unfinished output for the upper bound.
    complete = [p for p in predictions if not p["truncated"] and p["generated_tokens"] <= cap]
    unfinished = len(predictions) - len(complete)
    correct = sum(p["correct"] for p in complete)
    tokens = sum(min(cap, p["generated_tokens"]) for p in predictions)
    return {"correct_lower": correct, "correct_upper": correct + unfinished,
            "unfinished": unfinished, "mean_output_tokens": tokens / len(predictions)}


def main():
    rows, manifest = load_split(ARCHIVE / "inputs/gsm8k", "val")
    runs = {name: reconstruct(name, rows) for name in ARMS}
    result = {"split": "val", "n": len(rows), "sha256": manifest["sha256"]["val.jsonl"],
              "arms": {}, "paired": {}}
    for arm, (before, full) in runs.items():
        scores = {}
        for cap, outputs in ((256, before), (512, full)):
            scores[str(cap)] = {"correct": sum(p["correct"] for p in outputs),
                                "truncated": sum(p["truncated"] for p in outputs),
                                "mean_output_tokens": sum(p["generated_tokens"] for p in outputs) / len(rows)}
        scores["intermediate_bounds"] = {str(c): summarize_at_cap(full, c) for c in (288, 320, 384, 448)}
        scores["512_minus_256"] = compare(full, before)
        result["arms"][arm] = scores
    for index, cap in enumerate((256, 512)):
        a = runs["on_policy_reverse"][index]
        for other in ("sft", "fixed_reverse"):
            result["paired"][f"on_policy_minus_{other}_{cap}"] = compare(a, runs[other][index])
    short, long = runs["on_policy_reverse"]
    losses = [i for i, prediction in enumerate(short)
              if runs["sft"][0][i]["correct"] and not prediction["correct"]]
    result["sft_only_at_256"] = {
        "n": len(losses),
        "recovered_ids": [rows[i]["id"] for i in losses if long[i]["correct"]],
        "remaining_ids": [rows[i]["id"] for i in losses if not long[i]["correct"]],
    }
    write_json(ARCHIVE / "length-validation.json", result)


if __name__ == "__main__":
    main()
