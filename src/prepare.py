"""Prepare fixed train/validation/test splits, keeping the official test held out."""

import argparse
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

from .core import (PROJECT, check_splits, file_hash, question_key, read_jsonl,
                   write_json, write_jsonl)


GSM8K_GIT_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"


def upstream_gsm8k(revision):
    """Read the official OpenAI JSONL release, retaining its original row IDs."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("gsm8k-git requires an exact 40-character Git commit")
    base = f"https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data"
    splits = {}
    for name in ("train", "test"):
        with urlopen(f"{base}/{name}.jsonl", timeout=45) as response:
            splits[name] = [
                {"id": f"gsm8k-{name}-{i}", **json.loads(line)}
                for i, line in enumerate(response) if line.strip()
            ]
    metadata = {"source": "openai/grade-school-math", "config": "main", "revision": revision,
                "license": "MIT", "source_url": base}
    return splits["train"], splits["test"], metadata


def split_rows(train, test, train_size, val_size, test_size, seed):
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split sizes must be positive")
    # Keep one question only; exclude test questions seen anywhere in source train.
    seen = set()
    unique_train, unique_test = [], []
    for rows, destination in ((train, unique_train), (test, unique_test)):
        for row in rows:
            key = question_key(row["question"])
            if key not in seen:
                seen.add(key)
                destination.append(row)
    rng = random.Random(seed)
    rng.shuffle(unique_train)
    rng.shuffle(unique_test)
    if len(unique_train) < train_size + val_size or len(unique_test) < test_size:
        raise ValueError("Requested more examples than the deduplicated source contains")
    splits = {
        "train": unique_train[val_size:val_size + train_size],
        "val": unique_train[:val_size],
        "test": unique_test[:test_size],
    }
    check_splits(splits)
    return splits


def prepare(source, output, train_size, val_size, test_size, seed=42, revision="main"):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if source == "demo":
        fixture = PROJECT / "examples" / "toy_math.jsonl"
        rows = read_jsonl(fixture)
        train = [row for row in rows if row["split"] == "train"]
        test = [row for row in rows if row["split"] == "test"]
        metadata = {"source": "handwritten-demo", "revision": file_hash(fixture),
                    "license": "CC0-1.0", "purpose": "pipeline checking only; not GSM8K"}
    elif source == "gsm8k-git":
        train, test, metadata = upstream_gsm8k(GSM8K_GIT_REVISION if revision == "main" else revision)
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info("openai/gsm8k", revision=revision).sha
        dataset = load_dataset("openai/gsm8k", "main", revision=revision,
                               cache_dir=str(PROJECT / "data" / "cache"))
        def convert(name):
            return [{"id": f"gsm8k-{name}-{i}", "question": row["question"],
                     "answer": row["answer"]} for i, row in enumerate(dataset[name])]
        train, test = convert("train"), convert("test")
        metadata = {"source": "openai/gsm8k", "config": "main", "revision": revision,
                    "license": "MIT", "fingerprints": {
                        name: dataset[name]._fingerprint for name in ("train", "test")}}
    splits = split_rows(train, test, train_size, val_size, test_size, seed)
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, rows in splits.items():
        filename = f"{name}.jsonl"
        write_jsonl(output / filename, rows)
        hashes[filename] = file_hash(output / filename)
    manifest = {**metadata, "seed": seed, "counts": {k: len(v) for k, v in splits.items()},
                "sha256": hashes}
    write_json(output / "manifest.json", manifest)
    print(f"Prepared {manifest['counts']} at {output}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["demo", "gsm8k", "gsm8k-git"], default="demo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--val-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    sizes = (8, 2, 4) if args.source == "demo" else (128, 32, 64)
    prepare(args.source, args.output,
            args.train_size if args.train_size is not None else sizes[0],
            args.val_size if args.val_size is not None else sizes[1],
            args.test_size if args.test_size is not None else sizes[2], args.seed, args.revision)


if __name__ == "__main__":
    main()
