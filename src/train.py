"""Train one LoRA adapter with answer-only or worked-solution supervision."""

import argparse
import time
from pathlib import Path

from .core import PROMPT_VERSION, build_feature, load_split, read_json, write_json
from .runtime import (TensorCollator, choose_device, environment, load_base,
                      resolve_revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--revision", help="Override model revision; use the SAME commit for both runs")
    parser.add_argument("--model-name", help="Override the base checkpoint, e.g. a local snapshot directory")
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value for a quick training check")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new run directory: {args.output}")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or positive")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    config = read_json(args.config)
    if args.model_name:
        config["model_name"] = args.model_name
    set_seed(config["seed"])
    train_rows, manifest = load_split(args.data_dir, "train")
    val_rows, _ = load_split(args.data_dir, "val")
    revision = resolve_revision(config["model_name"], args.revision or config["revision"])
    device, dtype = choose_device(args.device)
    print(f"Loading {config['model_name']} @ {revision}, device={device}, dtype={dtype}")
    model, tokenizer = load_base(config["model_name"], revision, device, dtype)

    def encode(rows):
        features = []
        for row in rows:
            # Refuse overlength examples in EITHER arm to keep the sample set fixed.
            for mode in ("answer_only", "reasoning"):
                feature = build_feature(tokenizer, row, mode, config["max_length"])
                if mode == config["mode"]:
                    features.append(feature)
        if len(features) != len(rows):
            raise ValueError("Config mode must be answer_only or reasoning")
        return features

    train_features, val_features = encode(train_rows), encode(val_rows)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=config["lora_r"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"], bias="none",
    ))
    if config["gradient_checkpointing"]:
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        "status": "started", "config": config, "resolved_revision": revision,
        "data_manifest": manifest, "prompt_version": PROMPT_VERSION,
        "device": device, "dtype": str(dtype), "environment": environment(),
        "max_steps": args.max_steps,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "training_examples": len(train_features),
        "input_tokens_per_epoch": sum(len(row["input_ids"]) for row in train_features),
        "supervised_tokens_per_epoch": sum(sum(x != -100 for x in row["labels"]) for row in train_features),
    }
    write_json(args.output / "run.json", run)
    training_args = TrainingArguments(
        output_dir=str(args.output / "trainer"),
        seed=config["seed"], data_seed=config["seed"],
        num_train_epochs=config["epochs"], max_steps=args.max_steps,
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        warmup_ratio=0.05, lr_scheduler_type="cosine", optim="adamw_torch",
        logging_steps=1, eval_strategy="no", save_strategy="no",
        report_to="none", use_cpu=device == "cpu", bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16, dataloader_pin_memory=device == "cuda",
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, label_names=["labels"], prediction_loss_only=True,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_features,
                      eval_dataset=val_features, processing_class=tokenizer,
                      data_collator=TensorCollator(tokenizer.pad_token_id))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = trainer.train()
    if device == "cuda":
        torch.cuda.synchronize()
    run["training_seconds"] = time.perf_counter() - started
    run["train_metrics"] = result.metrics
    run["optimizer_steps"] = trainer.state.global_step
    run["validation_metrics"] = trainer.evaluate()
    run["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    trainer.save_state()
    run["status"] = "completed"
    write_json(args.output / "run.json", run)
    print(f"Saved adapter and reproducibility metadata to {args.output}")


if __name__ == "__main__":
    main()
