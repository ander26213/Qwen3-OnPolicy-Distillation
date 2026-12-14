"""Score all prespecified adapters on exactly the same locked 1,024 GSM8K rows."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import PeftModel

from run_gkd import evaluate, generate
from src.core import (file_hash, load_split, prompt_text, read_json, read_jsonl, score_prediction,
                      summarize, write_json)
from src.runtime import load_base


def check_truncation(model, tokenizer, baseline, arm, out):
    """Validation-only 512-token diagnostic for answers truncated in the 256-token run."""
    old = read_jsonl(baseline/"paired-val"/f"{arm}_predictions.jsonl")
    val, _ = load_split(baseline/"data", "val")
    if [r["id"] for r in old] != [r["id"] for r in val]:
        raise ValueError("Validation prediction IDs differ from the frozen validation split")
    path = out/"diagnostic.jsonl"
    pending = [(r,o) for r,o in zip(val,old) if o["truncated"]]
    results = read_jsonl(path) if path.exists() else []
    if [r["id"] for r in results] != [r["id"] for r,_ in pending[:len(results)]]:
        raise ValueError("Truncation diagnostic output order changed")
    out.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8") as handle:
        for row,previous in pending[len(results):]:
            prompt = tokenizer(prompt_text(tokenizer,row["question"]),add_special_tokens=False)["input_ids"]
            started = time.perf_counter()
            tokens = generate(model,tokenizer,prompt,512,sample=False)
            result = score_prediction(row,tokenizer.decode(tokens,skip_special_tokens=True),len(tokens),
                                      time.perf_counter()-started,truncated=tokens[-1]!=tokenizer.eos_token_id)
            result["same_visible_prefix"] = (len(tokens)>=256 and tokenizer.decode(tokens[:256],
                                                skip_special_tokens=True)==previous["output"])
            result["correct_at_256"] = previous["correct"]
            handle.write(json.dumps(result,ensure_ascii=False)+"\n")
            handle.flush()
            results.append(result)
    matched = [r for r in results if r["same_visible_prefix"]]
    write_json(out/"summary.json",{"n_originally_truncated":len(results),
               "n_matching_prefix":len(matched),
               "rescued":sum(r["correct"] and not r["correct_at_256"] for r in matched),
               "lost":sum(not r["correct"] and r["correct_at_256"] for r in matched),
               "still_truncated":sum(r["truncated"] for r in matched)})


def main():
    runs = Path(os.environ.get("GKD_OUTPUTS", "outputs"))
    baseline, controls = runs/"gkd-scale-20261207", runs/"gkd-controls-20261209"
    destination = controls/"locked-gsm8k"
    rows, manifest = load_split(baseline/"data", "test")
    groups = {
        "sft": (baseline/"sft", "adapter"),
        "fixed_reverse": (baseline/"paired-val", "fixed_adapter"),
        "on_policy_reverse": (baseline/"paired-val", "on_policy_adapter"),
        "on_policy_equal_tokens": (controls/"equal-tokens", "on_policy_adapter"),
        "fixed_forward": (controls/"forward-equal-steps","fixed_adapter"),
        "on_policy_forward": (controls/"forward-equal-steps","on_policy_adapter"),
    }
    args = SimpleNamespace(eval_max_new_tokens=256)
    base, tokenizer = load_base(str(Path(os.environ.get("GKD_MODELS", "models")) / "Qwen3-8B"), None,
                                "cuda", torch.bfloat16)
    scores = {}
    for name,(run, adapter) in groups.items():
        meta = read_json(run/"run.json")
        assert meta["status"] == "completed" and meta["data_manifest"] == manifest
        out = destination/name
        out.mkdir(exist_ok=True, parents=True)
        config = {"data":manifest["sha256"]["test.jsonl"],
                  "weights":file_hash(run/adapter/"adapter_model.safetensors"), "cap":256}
        if (out/"config.json").is_file() and config != read_json(out/"config.json"):
            raise ValueError("Locked evaluation configuration changed")
        write_json(out/"config.json", config)
        model = PeftModel.from_pretrained(base, run/adapter).eval()
        dest = out/"predictions.jsonl"
        results = read_jsonl(dest) if dest.is_file() else []
        assert [r["id"] for r in results] == [r["id"] for r in rows[:len(results)]]
        with dest.open("a", encoding="utf-8") as handle:
            for i in range(len(results), len(rows), 8):
                batch = evaluate(model, tokenizer, rows[i:i+8], args, name)
                for row in batch:
                    handle.write(json.dumps(row, ensure_ascii=False)+"\n")
                handle.flush()
                results.extend(batch)
                print(name, len(results), "/", len(rows), flush=True)
        original_arm = {"sft":"sft","fixed_reverse":"fixed","on_policy_reverse":"on_policy"}.get(name)
        if original_arm:
            check_truncation(model,tokenizer,baseline,original_arm,controls/"cap-diagnostic-val"/name)
        base = model.unload()
        scores[name] = summarize(results)
    write_json(destination/"completed.json",scores)


if __name__ == "__main__":
    main()
