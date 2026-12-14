"""Audit matched predictions; diagnostic parsing never changes official scores."""

import argparse
import math
import random
import re
from pathlib import Path

from .core import file_hash, parse_answer, read_json, read_jsonl, write_json, write_jsonl
from .report import check_comparable


def wilson(successes, n, z=1.959963984540054):
    if n <= 0:
        raise ValueError("Empty sample")
    p = successes / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [max(0.0, center-half), min(1.0, center+half)]


def bracket_diagnostic(text):
    """Only relax brackets on the final #### line; do not mine prose for numbers."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    line = re.sub(r"^(####\s*)<([^<>]+)>$", r"\1\2", lines[-1].strip())
    return parse_answer(line)


def paired_statistics(base, other, repeats=2000, seed=42):
    if len(base) != len(other) or not base:
        raise ValueError("Expected aligned, nonempty samples")
    delta = [int(b)-int(a) for a, b in zip(base, other)]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta)
                   for _ in range(repeats))
    gains, losses = delta.count(1), delta.count(-1)
    discordant = gains+losses
    p = 1.0
    if discordant:
        p = min(1.0, 2*math.fsum(math.exp(
            math.lgamma(discordant+1)-math.lgamma(k+1)
            -math.lgamma(discordant-k+1)-discordant*math.log(2)
        ) for k in range(min(gains, losses)+1)))
    return {"accuracy_delta": sum(delta)/len(delta), "gains": gains, "losses": losses,
            "paired_bootstrap_95ci": [draws[int(.025*(repeats-1))],
                                       draws[int(.975*(repeats-1))]],
            "mcnemar_exact_two_sided_p": p,
            "bootstrap_repeats": repeats, "seed": seed,
            "interpretation": "Question sampling uncertainty; does not measure training-seed variance."}


def audit(run_dirs, output, repeats=2000, seed=42):
    if repeats < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata = [read_json(p / "metrics.json") for p in run_dirs]
    predictions = [read_jsonl(p / "predictions.jsonl") for p in run_dirs]
    check_comparable(metadata, predictions)
    baseline = next(i for i, m in enumerate(metadata) if m["label"] == "baseline")
    base = predictions[baseline]
    summaries, cases = [], []
    for path, meta, rows in zip(run_dirs, metadata, predictions):
        for row in rows:
            if parse_answer(row["output"]) != row["prediction"]:
                raise ValueError(f"Prediction disagrees with strict parser: {row['id']}")
            if (row["prediction"] == row["gold"]) != row["correct"]:
                raise ValueError(f"Incorrect correctness flag: {row['id']}")
        correct = sum(r["correct"] for r in rows)
        summary = {"run": str(path), "label": meta["label"], "n": len(rows),
                   "strict_accuracy": correct/len(rows), "wilson_95ci": wilson(correct, len(rows)),
                   "diagnostic_bracket_recoverable": sum(
                       r["prediction"] is None and bracket_diagnostic(r["output"]) == r["gold"]
                       for r in rows),
                   "files_sha256": {n: file_hash(path/n)
                                    for n in ("metrics.json", "predictions.jsonl")}}
        if meta["label"] != "baseline":
            summary["vs_baseline"] = paired_statistics(
                [r["correct"] for r in base], [r["correct"] for r in rows], repeats, seed)
        summaries.append(summary)
        for previous, row in zip(base, rows):
            category = ("correct" if row["correct"] else "truncated" if row["truncated"]
                        else "format_failure" if row["prediction"] is None else "numeric_mismatch")
            cases.append({"run": str(path), "id": row["id"], "category": category,
                          "gained": not previous["correct"] and row["correct"],
                          "lost": previous["correct"] and not row["correct"],
                          "gold": row["gold"], "output": row["output"],
                          "diagnostic_prediction": bracket_diagnostic(row["output"]),
                          "human_root_cause": None})
    output.mkdir(parents=True)
    write_json(output/"audit.json", {"runs": summaries, "split": metadata[0]["split"],
               "source": metadata[0]["data_manifest"]["source"],
               "official_parser_unchanged": True,
               "limits": ["Pairwise exploratory tests are uncorrected for multiple comparisons.",
                          "Numeric mismatch is an observable symptom, not proof of arithmetic error."]})
    write_jsonl(output/"cases.jsonl", cases)
    print(output/"audit.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    audit(a.runs, a.output, a.repeats, a.seed)


if __name__ == "__main__":
    main()
