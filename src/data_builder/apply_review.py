"""Apply completed manual review without overwriting generated candidates."""

import argparse
import json
from pathlib import Path

from .build_dialects import paired_rows
from .build_questions import write_question_set
from .common import DIALECTS, ROOT, digest, read_jsonl, write_json, write_jsonl
from .reviewing import review_rejections
from .validate import validate_questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Defaults to the final selected question set")
    parser.add_argument("--dialect-dir", type=Path, default=ROOT / "data/dialects")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/dialects/reviewed")
    args = parser.parse_args()
    input_dir = args.input_dir or args.dialect_dir / "questions"
    if args.output_dir.resolve() in (input_dir.resolve(), args.dialect_dir.resolve()):
        parser.error("Reviewed output must use a separate directory")
    review_path = args.dialect_dir / "review.jsonl"
    if not review_path.is_file():
        parser.error(f"Missing {review_path}. Run src.data_builder.build_dialects first to generate the review sample.")
    try:
        reviews = read_jsonl(review_path)
    except (json.JSONDecodeError, OSError) as exc:
        parser.error(f"Could not read {review_path}: {exc}")
    undecided = sum(row.get("decision") not in ("accept", "reject") for row in reviews)
    if undecided:
        parser.error(
            f"Manual review is incomplete: {undecided} of {len(reviews)} entries are pending or invalid. "
            f"Open {review_path}, compare each original_question with question, and set decision to "
            "'accept' if the meaning is preserved or 'reject' if it changed. Save the file and rerun "
            "this command. Reviewed files have not been created or updated."
        )
    candidates = [row for d in DIALECTS for row in read_jsonl(args.dialect_dir / f"candidates_{d}.jsonl")]
    if not (input_dir / "manifest.json").is_file() or not (args.dialect_dir / "review_manifest.json").is_file():
        parser.error("Run src.data_builder.build_dialects first to fill and save the final 500-per-dataset selection")
    bases = validate_questions(input_dir)
    review_manifest = json.loads((args.dialect_dir / "review_manifest.json").read_text(encoding="utf-8"))
    if digest(bases) != review_manifest["selected_input_sha256"]:
        parser.error("Final question selection changed; rerun src.data_builder.build_dialects")
    if {r["id"] for r in reviews} != set(review_manifest["required_ids"]):
        parser.error("Review entries are missing or do not match the assigned sample")
    try:
        rejected = review_rejections(reviews, candidates)
    except ValueError as exc:
        parser.error(str(exc))
    selected_ids = {r["id"] for r in bases}
    if rejected & selected_ids:
        parser.error(
            f"{len(rejected & selected_ids)} selected question families were rejected. "
            "Rerun src.data_builder.build_dialects with .venv-dialect to replace them, "
            "then review the newly added replacement entries and rerun this command. "
            "No undersized reviewed dataset has been written."
        )
    selected_candidates = [r for r in candidates if r["base_id"] in selected_ids]
    rows, excluded = paired_rows(bases, selected_candidates)
    if excluded or len(rows) != len(bases) * 5:
        parser.error("Selected questions failed automatic checks; rerun src.data_builder.build_dialects for replacements")
    for split in ("dev", "test"):
        write_jsonl(args.output_dir / f"{split}.jsonl", (r for r in rows if r["split"] == split))
    write_json(args.output_dir / "report.json", {
        "manual_sample_review": "complete", "reviewed_rewrites": len(reviews),
        "manually_rejected_base_ids": sorted(rejected), "excluded_base_ids": excluded,
        "retained_base_questions": len(rows) // 5, "prompts": len(rows),
        "note": "Only the review sample was manually checked, not all rewrites.",
    })
    question_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    write_question_set(args.output_dir / "questions",
                       {s: [r for r in bases if r["split"] == s] for s in ("dev", "test")},
                       question_manifest["config"], question_manifest["sources"])
    print(f"Saved {len(rows)} prompts after manual sample review to {args.output_dir}")


if __name__ == "__main__":
    main()
