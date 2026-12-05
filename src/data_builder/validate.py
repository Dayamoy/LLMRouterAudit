"""Verify counts, split isolation, pairing, gold answers, options and numbers."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .checks import check_rewrite
from .common import DIALECTS, ROOT, file_digest, load_questions, prompt_for, read_jsonl


def validate_questions(directory):
    bases = load_questions(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    expected = {"gsm8k": config["gsm8k_count"], "mmlu": config["mmlu_count"]}
    if dict(Counter(r["dataset"] for r in bases)) != expected:
        raise ValueError("Unexpected dataset counts")
    if sum(r["split"] == "dev" for r in bases) != config["dev_count"]:
        raise ValueError("Unexpected dev size")
    for split in ("dev", "test"):
        if file_digest(directory / f"{split}.jsonl") != manifest["files"][split]:
            raise ValueError(f"Modified {split} file")
    for row in bases:
        if row["source_split"] != "test" or not row["question"].strip():
            raise ValueError(f"Invalid source question: {row['id']}")
        if row["prompt"] != prompt_for(row["question"], row.get("choices")):
            raise ValueError(f"Incorrect prompt: {row['id']}")
    return bases


def validate_dialects(bases, rows):
    by_id = {r["id"]: r for r in bases}
    families = defaultdict(set)
    ids = set()
    if not rows:
        raise ValueError("No usable dialect prompts")
    for row in rows:
        base = by_id[row["base_id"]]
        if row["id"] in ids or row["id"] != f"{base['id']}::{row['dialect']}":
            raise ValueError(f"Invalid or duplicate prompt ID: {row['id']}")
        ids.add(row["id"])
        for key in ("split", "dataset", "answer", "choices", "subject", "source_index", "source_split"):
            if row.get(key) != base.get(key):
                raise ValueError(f"Changed {key}: {row['id']}")
        if row["original_question"] != base["question"]:
            raise ValueError(f"Wrong original question: {row['id']}")
        if row["dialect"] == "standard" and row["question"] != base["question"]:
            raise ValueError(f"Standard question was rewritten: {row['id']}")
        if not row["qa"]["ok"] or not check_rewrite(base["question"], row["question"])["ok"]:
            raise ValueError(f"Failed number check: {row['id']}")
        if row["prompt"] != prompt_for(row["question"], row.get("choices")):
            raise ValueError(f"Incorrect formatted prompt: {row['id']}")
        families[base["id"]].add(row["dialect"])
    if any(dialects != {"standard", *DIALECTS} for dialects in families.values()):
        raise ValueError("Incomplete dialect families")
    return len(families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Defaults to final selected questions when available")
    parser.add_argument("--dialect-dir", type=Path)
    args = parser.parse_args()
    if args.dialect_dir:
        missing = [args.dialect_dir / f"{split}.jsonl" for split in ("dev", "test")
                   if not (args.dialect_dir / f"{split}.jsonl").is_file()]
        if missing:
            guidance = (
                "Reviewed files are created only after you complete review.jsonl and run "
                "src.data_builder.apply_review successfully. To validate the existing generated data "
                "before manual review, use --dialect-dir data/dialects."
                if args.dialect_dir.name == "reviewed" else
                "Generate the dialect output with src.data_builder.build_dialects first, "
                "or check that --dialect-dir points to the correct output directory."
            )
            parser.error(f"Missing dialect files: {', '.join(str(p) for p in missing)}. {guidance}")
    selected_dir = args.dialect_dir / "questions" if args.dialect_dir else None
    input_dir = args.input_dir or (selected_dir if selected_dir and selected_dir.is_dir() else ROOT / "data/processed")
    bases = validate_questions(input_dir)
    print(f"Step 1 validated: {len(bases)} questions with disjoint dev/test IDs")
    if args.dialect_dir:
        rows = []
        for split in ("dev", "test"):
            split_rows = read_jsonl(args.dialect_dir / f"{split}.jsonl")
            if any(r["split"] != split for r in split_rows):
                raise ValueError(f"Wrong split in {split}.jsonl")
            rows.extend(split_rows)
        families = validate_dialects(bases, rows)
        if {r["base_id"] for r in rows} != {r["id"] for r in bases}:
            parser.error("Final dialect set is undersized. Run src.data_builder.build_dialects to fill all question slots.")
        print(f"Step 2 automated checks passed: {families} paired questions, {len(rows)} prompts")
        print(f"Final unique-question counts: {dict(Counter(r['dataset'] for r in bases))}")


if __name__ == "__main__":
    main()
