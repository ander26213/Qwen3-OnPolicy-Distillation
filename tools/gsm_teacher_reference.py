"""Validation-only frozen teacher benchmark using the same greedy scoring rule."""
import argparse
import os
import json
import time
from pathlib import Path

import torch
from transformers import GenerationConfig

from run_gkd import prompt_text
from src.core import load_split, read_json, read_jsonl, score_prediction, summarize, write_json
from src.runtime import load_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-truncation", action="store_true",
                        help="Rerun only baseline-truncated validation rows up to 512 tokens")
    args = parser.parse_args()
    base = Path(os.environ.get("GKD_OUTPUTS", "outputs"))
    rows, manifest = load_split(base/"gkd-scale-20261207/data", "val")
    dest = base/"gkd-controls-20261209/teacher-val"
    previous = {}
    cap = 256
    if args.check_truncation:
        meta = read_json(dest/"completed.json")
        original = read_jsonl(dest/"predictions.jsonl")
        if meta["data"]!=manifest or [r["id"] for r in original]!=[r["id"] for r in rows]:
            raise ValueError("Teacher reference and frozen validation split disagree")
        previous = {r["id"]:r for r in original}
        rows = [r for r in rows if previous[r["id"]]["truncated"]]
        dest = dest.parent/"teacher-cap-diagnostic-val"
        cap = 512
    dest.mkdir(exist_ok=True)
    file = dest/"predictions.jsonl"
    results = read_jsonl(file) if file.exists() else []
    assert [r["id"] for r in results] == [r["id"] for r in rows[:len(results)]]
    model, tok = load_base(str(Path(os.environ.get("GKD_MODELS", "models")) / "Qwen3-14B"), None, "cpu", torch.bfloat16)
    model.requires_grad_(False).eval()
    tok.padding_side = "left"
    config = GenerationConfig(max_new_tokens=cap, do_sample=False, use_cache=True,
                              eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    with torch.inference_mode(), file.open("a", encoding="utf-8") as handle:
        for i in range(len(results),len(rows),8):
            batch = rows[i:i+8]
            inputs = tok([prompt_text(tok,r["question"]) for r in batch],return_tensors="pt",
                         padding=True, add_special_tokens=False, return_token_type_ids=False)
            start = time.perf_counter()
            output = model.generate(**inputs, generation_config=config, use_model_defaults=False)
            elapsed = time.perf_counter()-start
            for row, ids in zip(batch, output[:,inputs.input_ids.shape[1]:].tolist()):
                ended = tok.eos_token_id in ids
                if ended:
                    ids = ids[:ids.index(tok.eos_token_id)+1]
                result = score_prediction(row,tok.decode(ids,skip_special_tokens=True),len(ids),
                                          elapsed/len(batch),truncated=not ended)
                if args.check_truncation:
                    old = previous[row["id"]]
                    result["same_visible_prefix"] = (len(ids)>=256 and tok.decode(ids[:256],
                                                       skip_special_tokens=True)==old["output"])
                    result["correct_at_256"] = old["correct"]
                handle.write(json.dumps(result,ensure_ascii=False)+"\n")
                results.append(result)
            handle.flush()
            print(f"teacher {len(results)}/{len(rows)}",flush=True)
    summary = {"model":"Qwen3-14B frozen","dtype":"cpu/bfloat16", "batch_size":8,
               "max_new_tokens":cap,"data":manifest,"metrics":summarize(results)}
    if args.check_truncation:
        matched = [r for r in results if r["same_visible_prefix"]]
        summary["diagnostic"] = {
            "originally_truncated":len(rows), "verified_prefix":len(matched),
            "rescued":sum(r["correct"] and not r["correct_at_256"] for r in matched),
            "lost":sum(not r["correct"] and r["correct_at_256"] for r in matched),
            "still_truncated":sum(r["truncated"] for r in matched),
        }
    write_json(dest/"completed.json",summary)


if __name__ == "__main__":
    main()
