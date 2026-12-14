"""Audit paired model predictions and quantify differences across identical questions."""
import argparse
import os
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

import numpy as np

from hotpot_task import facts, parse, rows_for, sentences
from src.core import file_hash, load_split, parse_answer, read_json, read_jsonl, write_json


def paired_delta(difference):
    """Question-resampling interval, conditional on the observed seed(s)."""
    delta = np.array(difference, dtype=float)
    rng = np.random.default_rng(42)
    means = np.concatenate([delta[rng.integers(len(delta), size=(100, len(delta)))].mean(1)
                            for _ in range(30)])
    return {"delta_pp":100*delta.mean(), "paired_bootstrap_95_pp":(100*np.quantile(means,[.025,.975])).tolist(),
            "n":len(delta)}


def read_gsm(groups, frozen=None):
    answers = {}
    error_types = {}
    summary = {}
    ids = [r["id"] for r in frozen] if frozen is not None else None
    expected = [(r["question"],parse_answer(r["answer"])) for r in frozen] if frozen is not None else None
    for name, path in groups.items():
        rows = read_jsonl(path)
        keys = [r["id"] for r in rows]
        if len(keys) != len(set(keys)) or (ids is not None and ids != keys):
            raise ValueError("Prediction IDs/order differ")
        ids = keys
        labels = [(r["question"],r["gold"]) for r in rows]
        if expected is not None and labels != expected:
            raise ValueError(f"{name}: saved questions or gold answers differ")
        expected = labels
        for r in rows:
            prediction = parse_answer(r["output"])
            if r["gold"] is None or prediction != r["prediction"] or (prediction == r["gold"]) != r["correct"]:
                raise ValueError(f"{name}: recorded score differs from decoded answer for {r['id']}")
        answers[name] = np.array([r["correct"] for r in rows], dtype=int)
        error_types[name] = np.array([
            ("unparsed" if r["prediction"] is None else "wrong_number") +
            ("_truncated" if r["truncated"] else "_ended") for r in rows])
        summary[name] = {"n":len(rows),"correct":int(answers[name].sum()),
                         "truncated":sum(r["truncated"] for r in rows),
                         "parse_fail":sum(r["prediction"] is None for r in rows)}
    comparisons = {}
    contrasts = [(name, "sft") for name in answers if name != "sft"]
    contrasts += [
        ("on_policy_reverse", "fixed_reverse"),       # equal steps, reverse KL
        ("on_policy_equal_tokens", "fixed_reverse"),  # equal response tokens
        ("on_policy_forward", "fixed_forward"),       # equal steps, forward KL
        ("fixed_forward", "fixed_reverse"),           # change loss on the same arm
        ("on_policy_forward", "on_policy_reverse"),
        ("on_policy_equal_tokens", "on_policy_reverse"),
    ]
    for name, baseline in contrasts:
        if name not in answers or baseline not in answers:
            continue
        delta = answers[name]-answers[baseline]
        comparisons[name+" minus "+baseline] = {**paired_delta(delta),
            "only_first":int((delta>0).sum()),"only_second":int((delta<0).sum()),
            "second_error_when_only_first_correct":dict(Counter(error_types[baseline][delta>0])),
            "first_error_when_only_second_correct":dict(Counter(error_types[name][delta<0]))}
    if {"on_policy_forward","fixed_forward","on_policy_reverse","fixed_reverse"} <= answers.keys():
        effect = ((answers["on_policy_forward"] - answers["fixed_forward"])
                  - (answers["on_policy_reverse"] - answers["fixed_reverse"]))
        comparisons["trajectory_by_kl_interaction"] = paired_delta(effect)
    return {"scores":summary,"comparisons":comparisons}


def audit_training(base, controls, complete):
    """Verify the comparison budgets against the ordered optimizer-step histories."""
    reference = base/"paired-val"
    groups = {"fixed_reverse":(reference,"fixed"),"on_policy_reverse":(reference,"on_policy")}
    if complete:
        groups.update(on_policy_equal_tokens=(controls/"equal-tokens","on_policy"),
                      fixed_forward=(controls/"forward-equal-steps","fixed"),
                      on_policy_forward=(controls/"forward-equal-steps","on_policy"))
    starting_hash = file_hash(base/"sft/adapter/adapter_model.safetensors")
    train_set = {r["id"] for r in read_jsonl(base/"data/train.jsonl")}
    manifest = read_json(base/"data/manifest.json")
    ids, stats = {}, {}
    for name,(run,arm) in groups.items():
        meta = read_json(run/"run.json")
        if (meta["status"]!="completed" or meta["sft_adapter_sha256"]!=starting_hash
                or meta["data_manifest"]!=manifest):
            raise ValueError(f"Unmatched training provenance in {name}")
        records = read_jsonl(run/f"{arm}_training.jsonl")
        lengths = np.asarray([r["tokens"] for r in records])
        if not len(records) or lengths.min()<1 or lengths.max()>256:
            raise ValueError(f"Invalid training lengths for {name}")
        ids[name] = [r["id"] for r in records]
        if len(set(ids[name]))!=len(records) or not set(ids[name])<=train_set:
            raise ValueError(f"Unexpected training questions for {name}")
        stats[name] = {"steps":len(records), "distinct_questions":len(set(ids[name])),
                       "response_tokens":int(lengths.sum()), "median_length":float(np.median(lengths)),
                       "without_eos":sum(not r["ended_with_eos"] for r in records)}
    full_order = ids["fixed_reverse"]
    if len(full_order)!=len(train_set) or any(seq!=full_order[:len(seq)] for seq in ids.values()):
        raise ValueError("Training order differs across arms")
    for name, seq in ids.items():
        if name!="on_policy_equal_tokens" and len(seq)!=len(full_order):
            raise ValueError(f"Equal-step arm {name} did not see the complete training split")
    if complete and stats["on_policy_equal_tokens"]["response_tokens"]!=stats["fixed_reverse"]["response_tokens"]:
        raise ValueError("Equal-token budget mismatch")
    return {"start_sha256":starting_hash,"arms":stats}


def audit_corrections(root, seed, candidates):
    seed_root = root/str(seed)
    pool = read_jsonl(seed_root/"pool/outputs.jsonl")
    if [p["id"] for p in pool] != list(candidates):
        raise ValueError(f"Seed {seed}: candidate predictions and frozen pool differ")
    predicted = {p["id"]:p["text"] for p in pool}
    source = seed_root/"on_policy/adapter"
    histories, budgets, summary = {}, set(), {}
    for arm in ("repair", "random_extra", "evidence_sft"):
        run = seed_root/arm
        config = read_json(run/"config.json")
        if (config["stage"] != arm or int(config["seed"]) != seed or Path(config["adapter"]) != source
                or Path(config["pool"]) != seed_root/"pool/outputs.jsonl"):
            raise ValueError(f"{seed}/{arm}: different starting adapter, seed or candidate pool")
        history = read_json(run/"training.json")
        ids = [h["id"] for h in history]
        if len(ids) != len(set(ids)) or not 1 <= len(ids) <= 256 or not set(ids) <= candidates.keys():
            raise ValueError(f"{seed}/{arm}: unexpected training questions")
        for h in history:
            row = candidates[h["id"]]
            gold = facts(row)
            valid = {k:f for k,f,_ in sentences(row) if f in gold}
            hints = set(h["retained"])
            if arm == "evidence_sft":
                if hints:
                    raise ValueError("Unexpected hints in conventional evidence SFT")
            elif not hints or not hints < valid.keys():
                raise ValueError("Hints must be a nonempty, proper subset of citeable gold")
            if arm == "repair":
                _, cited = parse(row,predicted[h["id"]])
                if {valid[k] for k in hints} != set(cited) & set(valid.values()):
                    raise ValueError("Targeted hints differ from the student's correct evidence")
        observed = sum(h["tokens"] for h in history)
        result = read_json(run/"completed.json")["result"]
        if min(h["tokens"] for h in history) < 1 or (len(ids), observed, observed) != (
                result["examples"], result["response_tokens"], result["budget"]):
            raise ValueError(f"{seed}/{arm}: inconsistent target budget or example count")
        histories[arm] = [(h["id"],h["tokens"]) for h in history]
        budgets.add(observed)
        summary[arm] = {"examples":len(ids), "target_tokens":observed,
                        "prompt_tokens":sum(h["prompt_tokens"] for h in history)}
    if len(budgets) != 1 or histories["repair"] != histories["evidence_sft"]:
        raise ValueError(f"Seed {seed}: unequal budgets or unmatched targeted examples")
    return summary


def hotpot_items(path, rows, official):
    outputs = read_jsonl(path/"outputs.jsonl")
    if [r["id"] for r in outputs] != [r["id"] for r in rows]:
        raise ValueError(f"{path}: evaluation IDs differ from the frozen split")
    totals = Counter()
    items = []
    for row, output in zip(rows,outputs):
        answer, cited = parse(row,output["text"])
        gold = facts(row)
        ok, answer_precision, answer_recall = official["update_answer"](totals,answer,row["answer"])
        evidence_em, evidence_precision, evidence_recall = official["update_sp"](totals,cited,gold)
        precision = answer_precision*evidence_precision
        recall = answer_recall*evidence_recall
        joint = 2*precision*recall/(precision+recall) if precision+recall else 0.
        totals.update({"joint_em":ok*evidence_em,"joint_prec":precision,"joint_recall":recall,"joint_f1":joint})
        items.append((ok,cited,gold,joint))
    scores = read_json(path/"metrics.json")
    if set(scores)!=set(totals) or any(not np.isclose(totals[k]/len(rows),v,atol=1e-12,rtol=0)
                                       for k,v in scores.items()):
        raise ValueError(f"{path}: recorded official scores do not match raw decoded outputs")
    return items,scores


def hotpot_report(root, split):
    sys.modules.setdefault("ujson", json)
    official = runpy.run_path(str(root/"scorer/hotpot_evaluate_v1.py"))
    rows = rows_for(root,split)
    metrics, differences, errors = {}, {}, {}
    arms = ("fixed","on_policy","repair","random_extra","evidence_sft")
    candidates = {r["id"]:r for r in rows_for(root,"corrections")}
    paired, paired_joint, training, diagnostics = {}, {}, {}, {}
    _, sft_scores = hotpot_items(root/"sft"/split,rows,official)
    for seed in (42,43,44):
        em, joint_f1 = {}, {}
        evidence_complete = {}
        partial_indices, wrong_distractor_ids = [], []
        training[str(seed)] = audit_corrections(root,seed,candidates)
        for arm in arms:
            path = root/str(seed)/arm
            tag = f"{seed}/{arm}"
            items,metrics[tag] = hotpot_items(path/split,rows,official)
            joint_f1[arm] = np.asarray([item[3] for item in items])
            correct, complete, counts = [], [], Counter()
            for index, (ok,cited,expected,_) in enumerate(items):
                row = rows[index]
                overlap = set(cited) & expected
                evidence = ("complete" if expected.issubset(cited) else "partial" if overlap else "none")
                counts[f"{evidence}_{'correct' if ok else 'wrong'}"] += 1
                correct.append(ok)
                complete.append(evidence == "complete")
                if split == "val" and arm == "on_policy":
                    if evidence == "partial":
                        partial_indices.append(index)
                    gold_titles = {title for title, _ in expected}
                    distractors = set(row["context"]["title"]) - gold_titles
                    if not ok and any(title in distractors for title, _ in cited):
                        wrong_distractor_ids.append(row["id"])
            em[arm] = np.array(correct,dtype=int)
            evidence_complete[arm] = np.array(complete,dtype=int)
            errors[tag] = counts
        for first,second in (("on_policy","fixed"),("repair","on_policy"),("repair","random_extra"),
                              ("repair","evidence_sft")):
            key = first+" minus "+second
            delta = em[first]-em[second]
            differences[f"{seed}/{key}"] = paired_delta(delta)
            paired.setdefault(key,[]).append(delta)
            paired_joint.setdefault(key,[]).append(joint_f1[first]-joint_f1[second])
        if split == "val":
            subgroup = {}
            for arm in ("on_policy","repair","random_extra","evidence_sft"):
                selected = em[arm][partial_indices]
                baseline = em["on_policy"][partial_indices]
                covered = evidence_complete[arm][partial_indices]
                subgroup[arm] = {"answers_correct":int(selected.sum()),
                                 "complete_gold_coverage":int(covered.sum()),
                                 "complete_gold_but_wrong":int(((covered == 1) & (selected == 0)).sum()),
                                 "wrong_to_correct":int((selected>baseline).sum()),
                                 "correct_to_wrong":int((selected<baseline).sum())}
            diagnostics[str(seed)] = {
                "on_policy_partial_ids":[rows[i]["id"] for i in partial_indices],
                "on_policy_wrong_with_distractor_citation_ids":wrong_distractor_ids,
                "partial_cohort":subgroup}
    return {"scores":metrics,"error_counts":errors,"correction_training":training,"per_seed_em":differences,
            "validation_diagnostics":diagnostics,
            "seed_mean_em":{key:paired_delta(np.mean(d,axis=0)) for key,d in paired.items()},
            "seed_mean_joint_f1":{key:paired_delta(np.mean(d,axis=0)) for key,d in paired_joint.items()},
            "sft":sft_scores}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["gsm-baseline","gsm-controls","gsm-final","hotpot-val","hotpot-final"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    parent = Path(os.environ.get("GKD_OUTPUTS", "outputs"))
    if args.stage in ("gsm-baseline", "gsm-controls"):
        base = parent/"gkd-scale-20261207/paired-val"
        groups = {k:base/f"{arm}_predictions.jsonl" for k,arm in
                  [("sft","sft"),("fixed_reverse","fixed"),("on_policy_reverse","on_policy")]}
        if args.stage == "gsm-controls":
            controls = parent/"gkd-controls-20261209"
            groups.update(on_policy_equal_tokens=controls/"equal-tokens/on_policy_predictions.jsonl",
                          fixed_forward=controls/"forward-equal-steps/fixed_predictions.jsonl",
                          on_policy_forward=controls/"forward-equal-steps/on_policy_predictions.jsonl")
        frozen, _ = load_split(base.parent/"data","val")
        result = read_gsm(groups,frozen)
        if args.stage == "gsm-controls" and (controls/"teacher-val/completed.json").is_file():
            result["teacher_check"] = read_gsm({"sft":groups["sft"],
                                                "teacher":controls/"teacher-val/predictions.jsonl"},frozen)
    elif args.stage == "gsm-final":
        controls = parent/"gkd-controls-20261209"
        base = controls/"locked-gsm8k"
        groups = read_json(base/"completed.json")
        frozen, _ = load_split(parent/"gkd-scale-20261207/data","test")
        result = read_gsm({k:base/k/"predictions.jsonl" for k in groups},frozen)
        result["validation_cap_check"] = {
            name:read_json(controls/"cap-diagnostic-val"/name/"summary.json")
            for name in ("sft","fixed_reverse","on_policy_reverse")}
        teacher_check = controls/"teacher-cap-diagnostic-val/completed.json"
        if teacher_check.is_file():
            diagnostic = read_json(teacher_check)["diagnostic"]
            result["validation_cap_check"]["teacher"] = {
                "n_originally_truncated":diagnostic["originally_truncated"],
                "n_matching_prefix":diagnostic["verified_prefix"],
                "rescued":diagnostic["rescued"],"lost":diagnostic["lost"],
                "still_truncated":diagnostic["still_truncated"]}
    else:
        result = hotpot_report(parent/"gkd-hotpot-20261209",
                               "val" if args.stage=="hotpot-val" else "locked_dev")
    if args.stage.startswith("gsm-"):
        result["training"] = audit_training(parent/"gkd-scale-20261207",parent/"gkd-controls-20261209",
                                            args.stage!="gsm-baseline")
    write_json(args.output, result)


if __name__ == "__main__":
    main()
