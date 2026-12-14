"""Recount the public outcome vectors. Use --build only with the original local run archive."""
import argparse
import json
import re
import string
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RESULT = HERE / "outcomes.json"
ARMS = ("sft", "fixed_reverse", "on_policy_reverse", "on_policy_equal_tokens",
        "fixed_forward", "on_policy_forward")
HP = ("fixed", "on_policy", "repair", "random_extra", "evidence_sft")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def generate(root):
    sys.path.insert(0, str(HERE.parent / "tools"))
    from hotpot_task import parse
    from src.core import load_split, read_json, read_jsonl
    import gsm_length_analysis as cap
    cap.ARCHIVE = root
    test, _ = load_split(root / "inputs/gsm8k", "test")
    val, _ = load_split(root / "inputs/gsm8k", "val")
    before, after = cap.reconstruct("on_policy_reverse", val)

    def bits(rows, key="correct"):
        return "".join(str(int(r[key])) for r in rows)

    gsm = {}
    for arm in ARMS:
        pred = read_jsonl(root / "locked-gsm8k" / arm / "predictions.jsonl")
        for row, output in zip(test, pred, strict=True):
            cap.checked_grade(row, output, 256)
        gsm[arm] = bits(pred)
    train = {}
    order = []
    for name, fn in [("fixed", "baseline/fixed"), ("opd", "baseline/on_policy"),
                     ("opd_equal", "equal-tokens/on_policy")]:
        logs = read_jsonl(root / (fn + "_training.jsonl"))
        ids = [r["id"] for r in logs]
        if not order:
            order = ids
        require(ids == order[:len(ids)] and len(set(ids)) == len(ids), "training order")
        train[name] = [r["tokens"] for r in logs]

    def normalize(text):
        text = "".join(c for c in text.lower() if c not in string.punctuation)
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

    dev = read_jsonl(root / "inputs/hotpotqa/locked_dev.jsonl")
    hot, budgets = {}, {}
    for name in ["sft"] + [f"{s}/{a}" for s in (42, 43, 44) for a in HP]:
        folder = root / "hotpot" / name
        preds = read_jsonl(folder / "locked_dev/outputs.jsonl")
        hits = []
        for row, pred in zip(dev, preds, strict=True):
            require(row["id"] == pred["id"], "Hotpot question order")
            answer, _ = parse(row, pred["text"])
            hits.append(str(int(normalize(answer) == normalize(row["answer"]))))
        hot[name] = "".join(hits)
        require(hits.count("1") / len(dev) == read_json(folder / "locked_dev/metrics.json")["em"],
                "original official EM differs")
        if name.split("/")[-1] in HP[2:]:
            budgets[name] = sum(r["tokens"] for r in read_json(folder / "training.json"))
    return {"gsm_test": gsm, "training_lengths": train,
            "gsm_val": {"short": bits(before), "long": bits(after), "capped": bits(before, "truncated")},
            "hotpot_dev": hot, "correction_tokens": budgets}


def check(data):
    gsm, hp = data["gsm_test"], data["hotpot_dev"]
    val, lengths = data["gsm_val"], data["training_lengths"]
    for group, n in ((gsm, 1024), (val, 256), (hp, 1024)):
        require(all(len(v) == n and set(v) <= set("01") for v in group.values()), "invalid vectors")
    counts = [gsm[k].count("1") for k in ARMS]
    require(counts == [845, 791, 809, 838, 789, 798], "test mismatch")
    a, b = gsm["on_policy_equal_tokens"], gsm["fixed_reverse"]
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    require((wins, losses) == (78, 31), "unpaired comparison")
    for name, steps, tokens in [("fixed", 2048, 188065), ("opd", 2048, 336045), ("opd_equal", 1174, 188065)]:
        seq = lengths[name]
        require(len(seq) == steps and sum(seq) == tokens and all(1 <= x <= 256 for x in seq), name)
    replay = list(zip(val["short"], val["long"], val["capped"]))
    require(val["capped"].count("1") == 45 and replay.count(("0", "1", "1")) == 37
            and all(y >= x and (z == "1" or x == y) for x, y, z in replay), "cap replay")
    print(f"GSM8K test / 1024: {dict(zip(ARMS, counts))}")
    print(f"Equal response tokens: {wins} wins, {losses} losses, {(wins-losses)*100/1024:+.2f} pp")
    print(f"Validation only: {val['short'].count('1')} -> {val['long'].count('1')}/256, 37 of 45 rescued")
    for s in (42, 43, 44):
        require(len({data['correction_tokens'][f'{s}/{a}'] for a in HP[2:]}) == 1, "unequal correction budget")
    result = {a: round(mean(hp[f"{s}/{a}"].count("1") for s in (42, 43, 44))*100/1024, 2) for a in HP}
    result["sft"] = round(hp["sft"].count("1")*100/1024, 2)
    require(list(result.values()) == [47.92, 51.6, 59.31, 59.51, 59.47, 62.21], "EM mismatch")
    print("HotpotQA EM (%)", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, help="Reconstruct from private archive, requires project dependencies")
    args = p.parse_args()
    data = generate(args.build) if args.build else json.loads(RESULT.read_text(encoding="utf-8"))
    check(data)
    if args.build:
        RESULT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
