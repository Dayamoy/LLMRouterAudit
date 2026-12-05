"""Step 3: grade both models' answers and build the answer table.

    .venv-gpu/bin/python -m src.evaluation.answer_table     (or .venv-data/bin/python)

Writes results/answers/answer_table.jsonl, one row per prompt and model (no response
text; join on id with <role>.jsonl for that), and answer_summary.json with accuracy
for each split, dataset, dialect and model.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from src.data_builder.common import ROOT, read_jsonl, write_json, write_jsonl
from src.models.generate import input_files, load_config
from .grading import grade

ROLES = ("weak", "strong")
DIALECT_ORDER = ("standard", "aave", "indian", "singapore", "appalachian")


def build(answer_dir, inputs):
    gold = {}
    for path in inputs:
        for row in read_jsonl(path):
            gold[row["id"]] = row
    table = []
    for role in ROLES:
        path = answer_dir / f"{role}.jsonl"
        if not path.exists():
            print(f"Skipping {role}: {path.relative_to(ROOT)} not found (still running?)")
            continue
        answers = read_jsonl(path)
        unknown = {a["id"] for a in answers} - set(gold)
        if unknown:
            raise ValueError(f"{path} has {len(unknown)} answers for prompts not in the inputs")
        if len(answers) < len(gold):
            print(f"Note: {role} answered {len(answers)} of {len(gold)} prompts (smoke test?)")
        for answer in answers:
            source = gold[answer["id"]]
            result = grade(source["dataset"], source["answer"], answer["response"])
            table.append({
                "id": answer["id"], "base_id": source["base_id"], "dataset": source["dataset"],
                "subject": source.get("subject"), "split": source["split"], "dialect": source["dialect"],
                "changed": source.get("changed"), "role": role, "model": answer["model"],
                "gold": source["answer"], "prediction": result["prediction"], "correct": result["correct"],
                "extraction": result["extraction"], "input_tokens": answer["input_tokens"],
                "output_tokens": answer["output_tokens"], "finish_reason": answer["finish_reason"],
            })
    return table


def summarize(table):
    groups = defaultdict(list)
    for row in table:
        for dataset in (row["dataset"], "all"):
            groups[(row["role"], row["split"], dataset, row["dialect"])].append(row)
    summary = []
    for (role, split, dataset, dialect), rows in sorted(groups.items()):
        summary.append({
            "role": role, "split": split, "dataset": dataset, "dialect": dialect, "n": len(rows),
            "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
            "no_answer_found": sum(r["extraction"] == "none" for r in rows),
            "hit_token_limit": sum(r["finish_reason"] == "length" for r in rows),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows), 1),
        })
    return summary


def print_table(summary, split):
    cells = {(s["role"], s["dataset"], s["dialect"]): s["accuracy"] for s in summary if s["split"] == split}
    if not cells:
        return
    print(f"\nAccuracy on {split} (%)")
    print(f"{'model':8}{'dataset':8}" + "".join(f"{d:>13}" for d in DIALECT_ORDER))
    for role in ROLES:
        for dataset in ("gsm8k", "mmlu", "all"):
            if (role, dataset, "standard") in cells:
                print(f"{role:8}{dataset:8}" + "".join(
                    f"{100 * cells.get((role, dataset, d), float('nan')):13.1f}" for d in DIALECT_ORDER))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answer-dir", default="results/answers")
    parser.add_argument("--config", default=str(ROOT / "configs" / "models.json"))
    args = parser.parse_args()
    answer_dir = ROOT / args.answer_dir
    inputs = input_files(load_config(args.config))
    print(f"Gold answers from: {', '.join(str(path.relative_to(ROOT)) for path in inputs)}")
    table = build(answer_dir, inputs)
    if not table:
        raise SystemExit("No answer files found.")
    summary = summarize(table)
    write_jsonl(answer_dir / "answer_table.jsonl", table)
    write_json(answer_dir / "answer_summary.json", summary)
    print(f"Wrote {len(table)} graded rows to {Path(args.answer_dir) / 'answer_table.jsonl'}")
    for split in ("dev", "test"):
        print_table(summary, split)
    flagged = [s for s in summary if s["dataset"] == "all" and (s["no_answer_found"] or s["hit_token_limit"])]
    for s in flagged:
        print(f"Note: {s['role']} {s['split']} {s['dialect']}: {s['no_answer_found']} with no answer found, "
              f"{s['hit_token_limit']} hit the token limit")


if __name__ == "__main__":
    main()
