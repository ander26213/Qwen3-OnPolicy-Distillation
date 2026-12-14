"""Data, token masking, and scoring. Only the Python standard library is needed."""

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PROMPT_VERSION = "math-v1-nonthinking"
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
FINAL_LINE = re.compile(rf"####\s*({NUMBER})\s*")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_answer(text):
    """Require a numeric #### answer on the LAST nonempty line; never guess."""
    lines = text.strip().splitlines()
    match = FINAL_LINE.fullmatch(lines[-1].strip()) if lines else None
    if not match:
        return None
    number = Decimal(match.group(1).replace(",", ""))
    if number == 0:
        return "0"
    value = format(number, "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def question_key(question):
    return " ".join(question.casefold().split())


def check_splits(splits):
    seen_ids, seen_questions = set(), set()
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"{name}: empty split")
        for row in rows:
            key = question_key(row["question"])
            if not key or row["id"] in seen_ids or key in seen_questions:
                raise ValueError(f"{name}: duplicate id/question or empty question: {row['id']}")
            if parse_answer(row["answer"]) is None:
                raise ValueError(f"{row['id']}: missing valid #### answer")
            seen_ids.add(row["id"])
            seen_questions.add(key)


def load_split(directory, split):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    filename = f"{split}.jsonl"
    if file_hash(directory / filename) != manifest["sha256"][filename]:
        raise ValueError(f"Data changed after preparation: {filename}")
    rows = read_jsonl(directory / filename)
    if len(rows) != manifest["counts"][split] or not rows:
        raise ValueError(f"Unexpected row count: {filename}")
    return rows, manifest


def target_text(row, mode):
    answer = parse_answer(row["answer"])
    if answer is None:
        raise ValueError(f"Invalid reference answer: {row['id']}")
    if mode == "answer_only":
        return f"#### {answer}"
    if mode != "reasoning":
        raise ValueError(f"Unknown supervision mode: {mode}")
    # GSM8K's <<expression=result>> annotations are calculator markup, not prose.
    reasoning = re.sub(r"<<.*?>>", "", row["answer"].rsplit("####", 1)[0]).strip()
    return f"{reasoning}\n#### {answer}".strip()


def prompt_text(tokenizer, question):
    messages = [{"role": "user", "content": (
        "Solve the math problem. You may explain your work. "
        "End with a line containing only '#### <number>'. "
        "Do not include units or currency symbols on that line.\n\n" + question
    )}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def build_feature(tokenizer, row, mode, max_length):
    """Mask the entire prompt (including Qwen's empty think prefix) and padding."""
    prompt = prompt_text(tokenizer, row["question"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token is None:
        raise ValueError("Tokenizer must define eos_token")
    full_ids = tokenizer(
        prompt + target_text(row, mode) + tokenizer.eos_token, add_special_tokens=False
    )["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokenizer merged across prompt/answer boundary; review chat template")
    if len(full_ids) > max_length:
        raise ValueError(
            f"{row['id']}: {len(full_ids)} tokens > max_length={max_length}. "
            "Increase max_length for BOTH configurations; do not silently truncate answers."
        )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    if all(label == -100 for label in labels):
        raise ValueError(f"{row['id']}: no supervised tokens")
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def pad_features(features, pad_token_id):
    length = max(len(feature["input_ids"]) for feature in features)
    batch = {name: [] for name in ("input_ids", "attention_mask", "labels")}
    for feature in features:
        count = length - len(feature["input_ids"])
        batch["input_ids"].append(feature["input_ids"] + [pad_token_id] * count)
        batch["attention_mask"].append(feature["attention_mask"] + [0] * count)
        batch["labels"].append(feature["labels"] + [-100] * count)
    return batch


def score_prediction(row, output, generated_tokens, latency_seconds, truncated=False):
    prediction, gold = parse_answer(output), parse_answer(row["answer"])
    if gold is None:
        raise ValueError(f"Invalid gold answer: {row['id']}")
    return {
        "id": row["id"], "question": row["question"], "output": output,
        "prediction": prediction, "gold": gold, "correct": prediction == gold,
        "generated_tokens": generated_tokens, "latency_seconds": latency_seconds,
        "truncated": truncated,
    }


def summarize(predictions):
    if not predictions:
        raise ValueError("Cannot score an empty prediction file")
    count = len(predictions)
    return {
        "n": count,
        "accuracy": sum(row["correct"] for row in predictions) / count,
        "parse_failure_rate": sum(row["prediction"] is None for row in predictions) / count,
        "truncation_rate": sum(row["truncated"] for row in predictions) / count,
        "mean_generated_tokens": sum(row["generated_tokens"] for row in predictions) / count,
        "mean_latency_seconds": sum(row["latency_seconds"] for row in predictions) / count,
    }
