"""Run a one-question GKD trace or a paired reference/on-policy experiment."""

import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import (PROMPT_VERSION, build_feature, file_hash, load_split, prompt_text, read_json,
                      score_prediction, summarize, write_json, write_jsonl)
from src.runtime import choose_device, environment, load_base


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["trace", "paired"])
    p.add_argument("--student", type=Path, required=True, help="Local student base checkpoint")
    p.add_argument("--teacher", type=Path, required=True, help="Local fixed teacher checkpoint")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory produced by src.prepare")
    p.add_argument("--sft-run", type=Path, help="Completed src.train run on the same frozen splits")
    p.add_argument("--output", type=Path, required=True, help="New directory")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--teacher-device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--teacher-temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=128, help="Continuation cap in both arms")
    p.add_argument("--trace-index", type=int, default=0, help="Zero-based row in train split")
    p.add_argument("--steps", type=int, default=4, help="Optimizer steps per arm (batch size 1)")
    p.add_argument("--arm", choices=["both", "fixed", "on_policy"], default="both")
    p.add_argument("--kl", choices=["reverse", "forward"], default="reverse")
    p.add_argument("--token-budget", type=int, help="Exact number of response tokens used per arm")
    p.add_argument("--eval-split", choices=["val", "test"], default="val")
    p.add_argument("--eval-size", type=int, default=2, help="Held-out questions for all three evaluations")
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.token_budget is not None and (args.mode != "paired" or args.token_budget < 1):
        p.error("--token-budget requires paired mode and a positive budget")
    if args.mode == "trace" and args.kl != "reverse":
        p.error("trace records reverse KL only")
    if args.mode == "paired" and not args.sft_run:
        p.error("paired mode requires --sft-run to initialize both arms")
    if min(args.steps, args.eval_size, args.eval_max_new_tokens, args.max_new_tokens) < 1:
        p.error("steps, eval-size and token limits must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in (args.teacher_temperature, args.learning_rate)):
        p.error("temperature and learning rate must be finite and positive")
    for path in (args.student, args.teacher):
        if not path.is_dir():
            p.error(f"Missing local model directory: {path}")
    return args


def prompt_and_reference(tokenizer, row, context, cap):
    feature = build_feature(tokenizer, row, "reasoning", context)
    ids = feature["input_ids"]
    start = next(i for i, label in enumerate(feature["labels"]) if label != -100)
    if start + cap > context:
        raise ValueError(f"{row['id']}: prompt plus continuation cap exceeds context")
    return ids[:start], ids[start:start + cap]


def generate(model, tokenizer, prompt, cap, sample):
    import torch
    from transformers import GenerationConfig

    model.eval()
    config = GenerationConfig(
        do_sample=sample, max_new_tokens=cap, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, use_cache=True,
        **({"temperature": 1.0, "top_k": 0, "top_p": 1.0} if sample else {}),
    )
    inputs = torch.tensor([prompt], device=model.device)
    with torch.no_grad():
        # Qwen's saved defaults can otherwise turn greedy validation into sampling
        # and replace temperature=1.0 on the student's on-policy trajectories.
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=config, use_model_defaults=False)
    return output[0, len(prompt):].tolist()


def score(student, teacher, tokenizer, prompt, response, temperature, trace=False, direction="reverse"):
    """Use teacher forcing on identical token IDs in both models."""
    import torch
    from src.gkd import distillation_kl_loss

    ids = torch.tensor([prompt + response], device=student.device)
    labels = ids.clone()
    labels[:, :len(prompt)] = -100
    with torch.no_grad():
        teacher_logits = teacher(input_ids=ids.to(teacher.device), use_cache=False).logits.to(student.device)
    student_logits = student(input_ids=ids, use_cache=False).logits
    loss = distillation_kl_loss(student_logits, teacher_logits, labels, direction=direction,
                                teacher_temperature=temperature)
    if not trace:
        return loss

    # Raw model log-probabilities (T=1) are distinct from the temperature-scaled loss.
    positions = slice(len(prompt) - 1, -1)
    actions = ids[:, len(prompt):].unsqueeze(-1)
    tokens = []
    for logits in (student_logits, teacher_logits):
        probs = logits[:, positions].float().log_softmax(-1).gather(-1, actions)
        tokens.append(probs.flatten().cpu().tolist())
    token_scores = [
        {"id": token, "token": tokenizer.convert_ids_to_tokens(token),
         "student_logprob": s, "teacher_logprob": t}
        for token, s, t in zip(response, *tokens)
    ]
    return {"text": tokenizer.decode(response, skip_special_tokens=True),
            "ended_with_eos": response[-1] == tokenizer.eos_token_id,
            "token_scores": token_scores, "reverse_kl": loss.item()}


def evaluate(model, tokenizer, rows, args, arm):
    results = []
    for row in rows:
        prompt = tokenizer(prompt_text(tokenizer, row["question"]), add_special_tokens=False)["input_ids"]
        if len(prompt) + args.eval_max_new_tokens > model.config.max_position_embeddings:
            raise ValueError(f"{row['id']}: evaluation exceeds model context")
        start = time.perf_counter()
        response = generate(model, tokenizer, prompt, args.eval_max_new_tokens, sample=False)
        text = tokenizer.decode(response, skip_special_tokens=True)
        results.append(score_prediction(row, text, len(response), time.perf_counter() - start,
                                        truncated=response[-1] != tokenizer.eos_token_id))
        if len(results) == 1 or len(results) % 8 == 0:
            print(f"{arm} evaluation {len(results)}/{len(rows)}", flush=True)
    return results


def paired(student, teacher, tokenizer, train, eval_rows, args, context):
    import torch
    from transformers import set_seed

    # The optimizer and ALL trainable weights restart at the same SFT state in each arm.
    params = [p for p in student.parameters() if p.requires_grad]
    initial = [p.detach().cpu().clone() for p in params]
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for module in student.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    rng = random.Random(args.seed)
    order = []
    while len(order) < args.steps:
        order.extend(rng.sample(range(len(train)), len(train)))
    metrics = {}
    def evaluate_and_save(arm):
        predictions = evaluate(student, tokenizer, eval_rows, args, arm)
        write_jsonl(args.output / f"{arm}_predictions.jsonl", predictions)
        metrics[arm] = summarize(predictions)

    def restore_start():
        with torch.no_grad():
            for param, original in zip(params, initial):
                param.copy_(original)

    for arm in (("fixed", "on_policy") if args.arm == "both" else (args.arm,)):
        set_seed(args.seed)
        restore_start()
        optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0)
        history = []
        used_tokens = 0
        for index in order[:args.steps]:
            row = train[index]
            cap = args.max_new_tokens
            if args.token_budget is not None:
                cap = min(cap, args.token_budget - used_tokens)
                if cap == 0:
                    break
            prompt, response = prompt_and_reference(tokenizer, row, context, cap)
            if arm == "on_policy":
                response = generate(student, tokenizer, prompt, cap, sample=True)
            student.train()
            optimizer.zero_grad(set_to_none=True)
            loss = score(student, teacher, tokenizer, prompt, response, args.teacher_temperature,
                         direction=args.kl)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{row['id']}: nonfinite reverse KL")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            used_tokens += len(response)
            history.append({"id": row["id"], "tokens": len(response),
                            "ended_with_eos": response[-1] == tokenizer.eos_token_id,
                            "loss": loss.item()})
            if len(history) == 1 or len(history) % 8 == 0:
                print(f"{arm} training {len(history)}/{args.steps} tokens={used_tokens} loss={loss.item():.4f}", flush=True)
        if args.token_budget is not None and used_tokens != args.token_budget:
            raise RuntimeError(f"{arm}: exhausted step limit after {used_tokens}/{args.token_budget} tokens")
        del optimizer
        student.save_pretrained(args.output / f"{arm}_adapter")
        write_jsonl(args.output / f"{arm}_training.jsonl", history)
        evaluate_and_save(arm)
    restore_start()
    evaluate_and_save("sft")
    return metrics


def main():
    args = arguments()
    import torch
    from transformers import set_seed
    from src.gkd import assert_shared_tokenizer

    if args.output.exists():
        raise FileExistsError(f"Choose a new directory: {args.output}")
    train, manifest = load_split(args.data_dir, "train")
    if args.mode == "paired":
        eval_rows, _ = load_split(args.data_dir, args.eval_split)
        if args.eval_size > len(eval_rows):
            raise ValueError("--eval-size exceeds held-out question count")
    elif not 0 <= args.trace_index < len(train):
        raise IndexError("--trace-index outside train split")

    if args.sft_run:
        run = read_json(args.sft_run / "run.json")
        if (run["status"] != "completed" or run["data_manifest"] != manifest
                or run["prompt_version"] != PROMPT_VERSION
                or Path(run["config"]["model_name"]).resolve() != args.student.resolve()):
            raise ValueError("--sft-run must match base model, data manifest and prompt version")

    set_seed(args.seed)
    device, _ = choose_device(args.device)
    teacher_device, _ = choose_device(args.teacher_device)
    dtype = getattr(torch, args.dtype)
    student, tokenizer = load_base(str(args.student), None, device, dtype)
    teacher, teacher_tokenizer = load_base(str(args.teacher), None, teacher_device, dtype)
    assert_shared_tokenizer(tokenizer, teacher_tokenizer)
    if student.config.vocab_size != teacher.config.vocab_size:
        raise ValueError("Model output vocabulary widths differ")
    if args.sft_run:
        from peft import PeftModel
        student = PeftModel.from_pretrained(student, args.sft_run / "adapter",
                                            is_trainable=args.mode == "paired")
    student.eval()
    teacher.requires_grad_(False).eval()
    context = min(student.config.max_position_embeddings, teacher.config.max_position_embeddings)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"status": "started", "config": {k: str(v) if isinstance(v, Path) else v
                                               for k, v in vars(args).items()},
                "data_manifest": manifest, "prompt_version": PROMPT_VERSION,
                "generation": {"use_model_defaults": False, "eval": "greedy",
                               "rollout": {"do_sample": True, "temperature": 1.0,
                                           "top_p": 1.0, "top_k": 0}},
                "sft_adapter_sha256": (file_hash(args.sft_run / "adapter" / "adapter_model.safetensors")
                                       if args.sft_run else None),
                "environment": environment(), "student_device": device,
                "teacher_device": teacher_device}
    write_json(args.output / "run.json", metadata)
    if args.mode == "trace":
        row = train[args.trace_index]
        prompt, fixed = prompt_and_reference(tokenizer, row, context, args.max_new_tokens)
        sampled = generate(student, tokenizer, prompt, args.max_new_tokens, sample=True)
        with torch.no_grad():
            trace = {"id": row["id"], "question": row["question"], "reference_answer": row["answer"],
                     "prompt_text": tokenizer.decode(prompt), "prompt_token_ids": prompt}
            for arm, response in (("fixed", fixed), ("on_policy", sampled)):
                trace[arm] = score(student, teacher, tokenizer, prompt, response,
                                   args.teacher_temperature, trace=True)
        write_json(args.output / "trace.json", trace)
    else:
        metadata["metrics"] = paired(student, teacher, tokenizer, train, eval_rows[:args.eval_size],
                                     args, context)
    metadata["status"] = "completed"
    write_json(args.output / "run.json", metadata)
    print(f"GKD {args.mode} completed at {args.output}", flush=True)


if __name__ == "__main__":
    main()
