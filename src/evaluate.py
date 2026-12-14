"""Generate and score a baseline or LoRA run on a fixed validation/test split."""

import argparse
import time
from pathlib import Path

from .core import (PROMPT_VERSION, load_split, prompt_text, read_json, score_prediction,
                   summarize, write_json, write_jsonl)
from .runtime import choose_device, environment, load_base, resolve_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--run-dir", type=Path, help="Training run containing adapter/ and run.json")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {args.output}")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")

    import torch
    from transformers import GenerationConfig, set_seed

    set_seed(args.seed)
    rows, manifest = load_split(args.data_dir, args.split)
    run = read_json(args.run_dir / "run.json") if args.run_dir else None
    if run:
        if run["status"] != "completed" or run["data_manifest"] != manifest:
            raise ValueError("Training is incomplete or evaluation data differs from training manifest")
        if run["prompt_version"] != PROMPT_VERSION:
            raise ValueError("Training and evaluation prompt versions differ")
        model_name, revision = run["config"]["model_name"], run["resolved_revision"]
    else:
        model_name = args.model_name
        revision = resolve_revision(model_name, args.revision)
    device, dtype = choose_device(args.device)
    model, tokenizer = load_base(model_name, revision, device, dtype)
    if run:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.run_dir / "adapter")
    model.eval()
    model.config.use_cache = True
    # Deliberately deterministic decoding for this small controlled experiment.
    # This is not Qwen's recommended sampling-based benchmark recipe.
    generation = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens,
                                  eos_token_id=tokenizer.eos_token_id,
                                  pad_token_id=tokenizer.pad_token_id, use_cache=True)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = []
    with torch.inference_mode():
        # Warm-up is excluded from reported per-example latency.
        warmup = tokenizer(prompt_text(tokenizer, "What is 1 + 1?"),
                           add_special_tokens=False, return_token_type_ids=False,
                           return_tensors="pt").to(device)
        model.generate(**warmup, generation_config=GenerationConfig(
            do_sample=False, max_new_tokens=1, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id))
        for row in rows:
            inputs = tokenizer(prompt_text(tokenizer, row["question"]),
                               add_special_tokens=False, return_token_type_ids=False,
                               return_tensors="pt").to(device)
            if inputs.input_ids.shape[1] + args.max_new_tokens > model.config.max_position_embeddings:
                raise ValueError(f"{row['id']}: prompt + generation exceeds model context")
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            output = model.generate(**inputs, generation_config=generation)
            if device == "cuda":
                torch.cuda.synchronize()
            latency = time.perf_counter() - started
            tokens = output[0, inputs.input_ids.shape[1]:].tolist()
            truncated = len(tokens) >= args.max_new_tokens and tokens[-1] != tokenizer.eos_token_id
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            predictions.append(score_prediction(row, text, len(tokens), latency, truncated))
            print(f"{len(predictions)}/{len(rows)} {row['id']}: correct={predictions[-1]['correct']}")
    metrics = summarize(predictions)
    metadata = {
        "label": run["config"]["mode"] if run else "baseline",
        "model_name": model_name, "resolved_revision": revision, "split": args.split,
        "data_manifest": manifest, "prompt_version": PROMPT_VERSION,
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "seed": args.seed},
        "device": device, "dtype": str(dtype), "environment": environment(),
        "training": run, "metrics": metrics,
    }
    write_jsonl(args.output / "predictions.jsonl", predictions)
    write_json(args.output / "metrics.json", metadata)
    print(metrics)


if __name__ == "__main__":
    main()
