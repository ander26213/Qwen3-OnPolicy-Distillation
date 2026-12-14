"""Freeze a larger GSM8K split, excluding every question used in the pilot."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import file_hash, load_split, question_key, write_json, write_jsonl
from src.prepare import GSM8K_GIT_REVISION, split_rows, upstream_gsm8k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    prior = set()
    for name in ("train", "val", "test"):
        rows, manifest = load_split(args.pilot, name)
        prior.update(question_key(row["question"]) for row in rows)
    train, test, source = upstream_gsm8k(GSM8K_GIT_REVISION)
    if source["revision"] != manifest["revision"]:
        raise ValueError("Pilot and new data must use the same source revision")
    def fresh(rows):
        return [row for row in rows if question_key(row["question"]) not in prior]

    splits = split_rows(fresh(train), fresh(test), 2048, 256, 1024, seed=42)
    args.output.mkdir(parents=True)
    hashes = {}
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        write_jsonl(path, rows)
        hashes[path.name] = file_hash(path)
    counts = {name: len(rows) for name, rows in splits.items()}
    write_json(args.output / "manifest.json", {
        **source, "seed": 42, "counts": counts, "sha256": hashes,
        "excluded_pilot_sha256": manifest["sha256"], "excluded_questions": len(prior),
    })
    print(f"Prepared {counts}, excluded {len(prior)} pilot questions")


if __name__ == "__main__":
    main()
