"""HotpotQA distractor inputs, structured outputs and official scoring."""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import file_hash, read_json, read_jsonl, write_json, write_jsonl


def rows_for(root, split):
    path = root / "frozen" / f"{split}.jsonl"
    manifest = read_json(root / "frozen/manifest.json")
    if file_hash(path) != manifest["sha256"][split]:
        raise ValueError(f"Frozen split changed: {split}")
    rows = read_jsonl(path)
    assert len(rows) == manifest["counts"][split]
    return rows


def facts(row):
    return set(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))


def sentences(row):
    for i, (title, lines) in enumerate(zip(row["context"]["title"], row["context"]["sentences"])):
        for j, line in enumerate(lines):
            yield f"{i}.{j}", (title, j), line.strip()


def encode_prompt(tok, row, retained=()):
    parts = ["Find all supporting sentences and answer the question. Output exactly two lines:",
             "Evidence: <space-separated sentence IDs>", "Answer: <short answer>", "", row["question"]]
    for i, (title, lines) in enumerate(zip(row["context"]["title"], row["context"]["sentences"])):
        parts.append(f"\nDocument {i}: {title}")
        parts.extend(f"{i}.{j} {line.strip()}" for j, line in enumerate(lines))
    if retained:
        parts.append("\nA partial evidence set is " + " ".join(retained)
                     + ". Complete the evidence set, then answer.")
    chat = tok.apply_chat_template([{"role": "user", "content": "\n".join(parts)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(chat, add_special_tokens=False)["input_ids"]


def reference(tok, row):
    gold = facts(row)
    ids = [key for key, fact, _ in sentences(row) if fact in gold]
    # The published data has a few sentence indices outside the supplied text.
    # Supervise only citeable training sentences. Official evaluation uses all original gold.
    if not ids:
        raise ValueError(f"No citeable gold sentence in {row['id']}")
    answer = "Evidence: " + " ".join(ids) + "\nAnswer: " + row["answer"]
    return tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]


def parse(row, text):
    valid = {key: fact for key, fact, _ in sentences(row)}
    evidence = re.search(r"(?im)^[ \t]*Evidence[ \t]*:[ \t]*([^\r\n]*)", text)
    answer = re.search(r"(?im)^[ \t]*Answer[ \t]*:[ \t]*([^\r\n]*)", text)
    keys = re.findall(r"\b\d+\.\d+\b", evidence[1]) if evidence else []
    # Preserve invalid citations as false positives for the official scorer.
    selected = [valid.get(k, ("__invalid__" + k, -1)) for k in dict.fromkeys(keys)]
    return (answer[1].strip() if answer else ""), selected


def official_metrics(root, out, rows, outputs):
    pred = {"answer": {}, "sp": {}}
    gold = []
    assert [r["id"] for r in rows] == [r["id"] for r in outputs]
    for row, output in zip(rows, outputs):
        qid = row["id"]
        pred["answer"][qid], pred["sp"][qid] = parse(row, output["text"])
        gold.append({"_id": qid, "answer": row["answer"], "supporting_facts": sorted(facts(row))})
    write_json(out / "predictions.json", pred)
    write_json(out / "gold.json", gold)
    scorer = root / "scorer/hotpot_evaluate_v1.py"
    if file_hash(scorer) != "d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0":
        raise ValueError("Official scorer hash mismatch")
    # Official code imports ujson only for json.load; provide the stdlib equivalent.
    call = "import json,runpy,sys; sys.modules['ujson']=json; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    result = subprocess.check_output([sys.executable, "-c", call, str(scorer),
                                      str(out / "predictions.json"), str(out / "gold.json")], text=True)
    metrics = ast.literal_eval(result.strip().splitlines()[-1])
    write_json(out / "metrics.json", metrics)
    return metrics
