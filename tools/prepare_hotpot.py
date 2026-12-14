"""Freeze distractor splits without looking at labels when selecting questions."""
import argparse
import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import file_hash, question_key, write_json, write_jsonl


def select(paths, count, excluded):
    # Stable hash ranking permits two small passes without loading the corpus into RAM.
    candidates = []
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(columns=["id", "question"]):
            for row in batch.to_pylist():
                rank = hashlib.sha256(("hotpot-42/" + row["id"]).encode()).digest()
                candidates.append((rank, row["id"], question_key(row["question"])))
    chosen = {}
    for _, qid, question in sorted(candidates):
        if question in excluded or qid in chosen:
            continue
        excluded.add(question)
        chosen[qid] = None
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError("Insufficient distinct questions")
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if row["id"] in chosen:
                    chosen[row["id"]] = row
    return list(chosen.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.parquet.glob("*.parquet"))
    hashes = {p.name: file_hash(p) for p in paths}
    expected = {
        "train-00000-of-00002.parquet": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
        "train-00001-of-00002.parquet": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
        "validation-00000-of-00001.parquet": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    }
    if hashes != expected:
        raise ValueError("Expected the three published distractor shards at the pinned revision")
    excluded = set()
    train = select(paths[:2], 4352, excluded)
    heldout = select(paths[2:], 1024, excluded)
    splits = {"train": train[:2048], "corrections": train[2048:4096], "val": train[4096:], "locked_dev": heldout}
    ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(ids) == len(set(ids))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        write_jsonl(args.output / f"{name}.jsonl", rows)
    write_json(args.output / "manifest.json", {
        "source": "hotpotqa/hotpot_qa", "variant": "distractor", "license": "CC BY-SA 4.0",
        "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
        "source_sha256": hashes,
        "counts": {k: len(v) for k, v in splits.items()},
        "sha256": {n: file_hash(args.output / f"{n}.jsonl") for n in splits},
    })


if __name__ == "__main__":
    main()
