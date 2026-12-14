"""Run one recoverable HotpotQA training, generation or evidence correction stage."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from peft import (LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict,
                  set_peft_model_state_dict)
from transformers import set_seed

from hotpot_task import (encode_prompt, facts, official_metrics, parse, reference, rows_for,
                         sentences)
from run_gkd import generate
from src.core import read_json, read_jsonl, write_json
from src.gkd import assert_shared_tokenizer, distillation_kl_loss
from src.runtime import load_base


def fixed_teacher_cache(root, teacher):
    source = Path(teacher.config._name_or_path)/"source_manifest.json"
    identity = (source.read_bytes(), torch.__version__.encode(), transformers.__version__.encode(),
                str(teacher.dtype).encode(), str(torch.get_num_threads()).encode(),
                torch.backends.cpu.get_cpu_capability().encode())
    key = hashlib.sha256(b"\0".join(identity)).hexdigest()
    location = root/"fixed-teacher-logits"/key
    location.mkdir(parents=True,exist_ok=True)
    return location


@torch.no_grad()
def teacher_targets(teacher, ids, keep, cache):
    ids = ids.cpu()
    if cache is None:
        return teacher(input_ids=ids,logits_to_keep=keep,use_cache=False).logits
    digest = hashlib.sha256(keep.to_bytes(8,"little") + ids.numpy().tobytes()).hexdigest()
    path = cache/(digest+".safetensors")
    if path.is_file():
        logits = load_file(str(path))["logits"]
        if logits.shape != (1,keep,teacher.config.vocab_size) or logits.dtype != teacher.dtype:
            raise ValueError(f"Invalid frozen teacher logits at {path}")
        return logits
    logits = teacher(input_ids=ids,logits_to_keep=keep,use_cache=False).logits
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    save_file({"logits":logits.contiguous()},str(temporary))
    os.replace(temporary,path)
    return logits


def plan_corrections(tok, rows, pool, seed):
    if [r["id"] for r in rows] != [p["id"] for p in pool]:
        raise ValueError("Correction pool IDs differ from frozen data")
    rng = random.Random(seed)
    targeted, random_control = [], []
    for row, sampled in zip(rows, pool):
        _, predicted = parse(row, sampled["text"])
        keys = {fact: key for key, fact, _ in sentences(row)}
        gold = facts(row) & keys.keys()
        kept = set(predicted) & gold
        if 0 < len(kept) < len(gold):
            targeted.append((row, tuple(sorted(keys[i] for i in kept))))
        if len(gold) >= 2:
            random_control.append((row, sorted(keys[f] for f in gold)))
    rng.shuffle(targeted)
    rng.shuffle(random_control)
    targeted = targeted[:256]
    if not targeted:
        raise ValueError("No partial-evidence examples: inspect transfer errors before correction")
    # The random example receives as many gold hints as its paired targeted
    # example if available, always leaving at least one fact to recover.
    general = []
    for (_, hints), (row, labels) in zip(targeted, random_control):
        general.append((row, sorted(rng.sample(labels, min(len(hints), len(labels)-1)))))
    budget = min(sum(len(reference(tok, r)) for r, _ in group) for group in (general, targeted))
    return targeted, general, budget


def train(args, model, tok, teacher, rows, out):
    rng = random.Random(args.seed)
    sequence = [(r, ()) for r in rows]
    rng.shuffle(sequence)
    budget = None
    cache = fixed_teacher_cache(args.root,teacher) if args.stage == "fixed" else None
    if args.stage in {"repair", "random_extra", "evidence_sft"}:
        targeted, general, budget = plan_corrections(tok, rows, read_jsonl(args.pool), args.seed)
        sequence = general if args.stage == "random_extra" else targeted
        if args.stage == "evidence_sft":
            sequence = [(r, ()) for r, _ in targeted]
    lr = 1e-4 if args.stage == "sft" else 1e-5
    accumulate = 8 if args.stage == "sft" else 1
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpoint = out / "checkpoint.pt"
    start = tokens = 0
    history = []
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["weights"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        start, tokens, history = state["index"], state["tokens"], state["history"]
    opt.zero_grad(set_to_none=True)
    for idx in range(start, len(sequence)):
        if budget is not None and tokens == budget:
            break
        row, kept = sequence[idx]
        prompt = encode_prompt(tok, row, kept)
        response = (generate(model, tok, prompt, 96, sample=True) if args.stage == "on_policy"
                    else reference(tok, row))
        if budget is not None:
            response = response[:budget-tokens]
        ids = torch.tensor([prompt + response], device=model.device)
        model.train()
        # Only project the answer suffix into the 152k vocabulary. Long document
        # prefixes still participate in attention and the gradient computation.
        keep = len(response)+1
        logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits
        if teacher is None:
            loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(response):])
        else:
            targets = teacher_targets(teacher,ids,keep,cache)
            labels = ids[:, -keep:].clone()
            labels[:, 0] = -100
            loss = distillation_kl_loss(logits, targets.to(ids.device), labels, teacher_temperature=0.1)
        if not torch.isfinite(loss):
            raise FloatingPointError(row["id"])
        (loss/accumulate).backward()
        tokens += len(response)
        done = idx+1 == len(sequence) or tokens == budget
        if (idx+1) % accumulate == 0 or done:
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        history.append({"id": row["id"], "tokens": len(response), "loss": loss.item(),
                        "prompt_tokens": len(prompt), "retained": list(kept)})
        if idx == 0 or (idx+1)%16 == 0 or done:
            print(f"{args.stage} {idx+1}/{len(sequence)} tokens={tokens} loss={loss.item():.4f}", flush=True)
        if (idx+1)%128 == 0 or done:
            torch.save({"index":idx+1, "tokens":tokens, "history":history,
                        "weights": get_peft_model_state_dict(model), "optimizer":opt.state_dict(),
                        "rng":torch.get_rng_state(), "gpu_rng":torch.cuda.get_rng_state()}, out/"pending.pt")
            os.replace(out/"pending.pt", checkpoint)
        if done:
            break
    if budget is not None and tokens != budget:
        raise ValueError("Correction budget incomplete")
    model.save_pretrained(out/"adapter")
    write_json(out/"training.json", history)
    return {"examples": len(history), "response_tokens": tokens, "budget": budget}


def evaluate(args, model, tok, rows, out):
    path = out / "outputs.jsonl"
    # Recover the last unfinished append if the process lost power.
    if path.exists():
        with path.open("rb+") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    f.seek(-len(line), 1)
                    f.truncate()
                    break
    outputs = read_jsonl(path) if path.is_file() else []
    if [x["id"] for x in outputs] != [x["id"] for x in rows[:len(outputs)]]:
        raise ValueError("Existing output does not match frozen order")
    with path.open("a", encoding="utf-8") as handle:
        for row in rows[len(outputs):]:
            response = generate(model, tok, encode_prompt(tok, row), 96, sample=False)
            result = {"id":row["id"], "text":tok.decode(response, skip_special_tokens=True),
                      "tokens":len(response), "eos":response[-1] == tok.eos_token_id}
            handle.write(json.dumps(result, ensure_ascii=False)+"\n")
            handle.flush()
            outputs.append(result)
            if len(outputs)%32 == 0:
                print(f"{args.split} {len(outputs)}/{len(rows)}", flush=True)
    return official_metrics(args.root, out, rows, outputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sft","fixed","on_policy","repair","random_extra","evidence_sft","eval"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["train","corrections","val","locked_dev"], required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--pool", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = {k:str(v) for k,v in vars(args).items()}
    if (out/"config.json").exists() and config != read_json(out/"config.json"):
        raise ValueError("Stage configuration changed")
    write_json(out/"config.json", config)
    if (out/"completed.json").is_file():
        return
    set_seed(args.seed)
    rows = rows_for(args.root, args.split)
    models = Path(os.environ.get("GKD_MODELS", "models"))
    base, tok = load_base(str(models/"Qwen3-8B"), None, "cuda", torch.bfloat16)
    if args.stage == "sft":
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                               target_modules=["q_proj","v_proj"], bias="none", task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=args.stage!="eval")
    teacher = None
    if args.stage in ("fixed","on_policy"):
        teacher, teacher_tok = load_base(str(models/"Qwen3-14B"), None, "cpu", torch.bfloat16)
        assert_shared_tokenizer(tok, teacher_tok)
        teacher.requires_grad_(False).eval()
    started = time.perf_counter()
    result = (evaluate(args, model, tok, rows, out) if args.stage == "eval"
              else train(args, model, tok, teacher, rows, out))
    write_json(out/"completed.json", {"seconds":time.perf_counter()-started, "result":result})


if __name__ == "__main__":
    main()
