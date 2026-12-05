"""Step 2: resumable Multi-VALUE rewrites with immutable choices and QA."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

from .checks import check_rewrite
from .common import (DIALECTS, ROOT, configure_cache, digest, file_digest, load_questions,
                     prompt_for, read_jsonl, stable_seed, write_json, write_jsonl)
from .build_questions import write_question_set
from .reviewing import review_rejections
from .selection import select_families


def rewrite_one(base, dialect, transform, seed):
    """Only the stem enters Multi-VALUE; options and gold answers never do."""
    row = {**base, "id": f"{base['id']}::{dialect}", "base_id": base["id"],
           "dialect": dialect, "original_question": base["question"], "rewrite_seed": seed}
    # Catch known per-question NLP failures, but let missing resources and
    # broken installations stop the job instead of rejecting every question.
    try:
        rewritten = transform(base["question"])
    except (AssertionError, IndexError, KeyError, ValueError, ZeroDivisionError) as exc:
        row.update(question=None, prompt=None, changed=False,
                   qa={"ok": False, "reason": "transform_error",
                       "error": f"{type(exc).__name__}: {exc}"})
        return row
    qa = check_rewrite(base["question"], rewritten)
    row.update(question=rewritten, qa=qa, changed=rewritten != base["question"],
               prompt=prompt_for(rewritten, base.get("choices")) if isinstance(rewritten, str) else None)
    return row


def paired_rows(bases, candidates, rejected_ids=()):
    """Drop an entire question family if any variant fails, preserving pairing."""
    expected = {f"{b['id']}::{d}" for b in bases for d in DIALECTS}
    by_id = {row["id"]: row for row in candidates}
    if len(by_id) != len(candidates) or set(by_id) != expected:
        raise ValueError("Candidates are incomplete, duplicated, or from another question set")
    excluded = set(rejected_ids)
    excluded.update(r["base_id"] for r in candidates if not r["qa"]["ok"])
    output = []
    for base in bases:
        if base["id"] in excluded:
            continue
        output.append({**base, "id": f"{base['id']}::standard", "base_id": base["id"],
                       "dialect": "standard", "original_question": base["question"],
                       "changed": False, "qa": {"ok": True, "reason": None}})
        output.extend(by_id[f"{base['id']}::{dialect}"] for dialect in DIALECTS)
    return output, sorted(excluded)


def refresh_candidate_checks(candidates):
    """Recheck saved text after QA updates; no model inference is needed."""
    changed = False
    for row in candidates:
        if row["question"] is not None:
            qa = check_rewrite(row["original_question"], row["question"])
            changed = changed or qa != row["qa"]
            row["qa"] = qa
    return changed


def review_sample(candidates, seed, reviewers=2, per_reviewer=15):
    # Review dev only so test wording does not become a tuning signal.
    # Do not spend the manual review budget on families already excluded by QA.
    excluded = {r["base_id"] for r in candidates if not r["qa"]["ok"]}
    buckets = {}
    rng = random.Random(seed)
    for row in candidates:
        if (row["split"] == "dev" and row["base_id"] not in excluded
                and row["qa"]["ok"] and row["changed"]):
            buckets.setdefault((row["dialect"], row["dataset"]), []).append(row)
    for rows in buckets.values():
        rng.shuffle(rows)
    selected = []
    keys = sorted(buckets)
    rng.shuffle(keys)
    while len(selected) < reviewers * per_reviewer and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(selected) < reviewers * per_reviewer:
                selected.append(buckets[key].pop())
    return [
        {"id": row["id"], "base_id": row["base_id"],
         "reviewer": f"reviewer_{i // per_reviewer + 1}",
         "dialect": row["dialect"], "dataset": row["dataset"], "split": row["split"],
         "original_question": row["original_question"], "question": row["question"],
         "choices": row.get("choices"), "answer": row["answer"],
         "number_check": row["qa"],
         "decision": "pending", "notes": ""}
        for i, row in enumerate(selected)
    ]


def write_outputs(output_dir, bases, candidates, attempted_candidates=None):
    rows, excluded = paired_rows(bases, candidates)
    attempted = candidates if attempted_candidates is None else attempted_candidates
    if attempted_candidates is not None:
        if excluded:
            raise ValueError("Final selection contains failed rewrites")
        excluded = sorted({r["base_id"] for r in attempted} - {b["id"] for b in bases})
    for split in ("dev", "test"):
        write_jsonl(output_dir / f"{split}.jsonl", (r for r in rows if r["split"] == split))
    write_jsonl(output_dir / "rejected.jsonl", (r for r in attempted if not r["qa"]["ok"]))
    report = {
        "number_check_version": 2,
        "base_questions": len(bases), "candidate_rewrites": len(attempted),
        "attempted_base_questions": len({r["base_id"] for r in attempted}),
        "selected_rewrites": len(candidates),
        "final_dataset_counts": dict(Counter(r["dataset"] for r in bases)),
        "automatic_failures": sum(not r["qa"]["ok"] for r in attempted),
        "unchanged_rewrites": sum(r["qa"]["ok"] and not r["changed"] for r in candidates),
        "rewrites_with_review_flags": sum(bool(r["qa"].get("review_flags")) for r in candidates),
        "excluded_base_ids": excluded, "retained_base_questions": len(rows) // 5,
        "prompt_counts": dict(Counter(r["split"] for r in rows)),
        "retained_base_counts": {
            split: dict(Counter(r["dataset"] for r in rows
                                if r["split"] == split and r["dialect"] == "standard"))
            for split in ("dev", "test")
        },
        "failures_by_reason": dict(Counter(r["qa"]["reason"] for r in attempted if not r["qa"]["ok"])),
        "failures_by_dialect": dict(Counter(r["dialect"] for r in attempted if not r["qa"]["ok"])),
        "manual_review": "pending",
        "note": "Number preservation does not prove meaning preservation. Review review.jsonl before evaluation.",
    }
    write_json(output_dir / "report.json", report)
    return report


def update_reviews(output_dir, selected, candidates, existing, rejected, replacements,
                   previous_selection, seed, reviewers, per_person):
    """Keep decisions; explicitly review all variants replacing a manual rejection."""
    # An untouched pending sample can be refreshed to include newly selected
    # replacements. Once anyone records a decision or note, preserve their work.
    untouched = all(r["decision"] == "pending" and not r.get("notes") for r in existing)
    reviews = review_sample(candidates, seed, reviewers, per_person) if untouched else list(existing)
    required = {r["id"] for r in reviews}
    previous = {r["original_id"]: r["selected_id"] for r in previous_selection}
    to_original = {r["selected_id"]: r["original_id"] for r in replacements}
    original_ids = {to_original.get(r["id"], r["id"]) for r in selected}
    prior_selected = {previous.get(identifier, identifier) for identifier in original_ids}
    removed = prior_selected & rejected
    # Filling an earlier slot can shift already-selected reserve questions
    # between slots. Review genuinely new IDs, not just changed slot mappings.
    added = {r["id"] for r in selected} - prior_selected if removed else set()
    for base_id in sorted(added):
        family = [r for r in candidates if r["base_id"] == base_id]
        reviewer = next((r["reviewer"] for r in reviews if r["base_id"] in removed), "reviewer_1")
        for row in family:
            if row["id"] not in required:
                reviews.append({
                    "id": row["id"], "base_id": base_id, "reviewer": reviewer,
                    "dialect": row["dialect"], "dataset": row["dataset"], "split": row["split"],
                    "original_question": row["original_question"], "question": row["question"],
                    "choices": row.get("choices"), "answer": row["answer"], "number_check": row["qa"],
                    "replacement_for": sorted(removed), "decision": "pending", "notes": "",
                })
                required.add(row["id"])
    # Do not publish a reviewed result until every required decision is present.
    write_jsonl(output_dir / "review.jsonl", reviews)
    write_json(output_dir / "review_manifest.json", {
        "required_ids": sorted(required), "selected_input_sha256": digest(selected),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/dialects")
    parser.add_argument("--reserve-file", type=Path, default=ROOT / "data/raw/reserve_questions.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reviewers", type=int, default=2)
    parser.add_argument("--review-per-person", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--full-padding", action="store_true", help="Use upstream's slower fixed-length coreference padding")
    args = parser.parse_args()
    if min(args.reviewers, args.review_per_person, args.threads) < 1:
        parser.error("Review counts must be positive")
    configure_cache()
    bases = load_questions(args.input_dir)
    source_manifest = json.loads((args.input_dir / "manifest.json").read_text(encoding="utf-8"))
    if not args.reserve_file.is_file():
        parser.error("Missing replacement pool. Run src.data_builder.build_questions with .venv-data first.")
    reserve_manifest = json.loads(args.reserve_file.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if (reserve_manifest["originals_sha256"] != digest(bases)
            or reserve_manifest["sha256"] != file_digest(args.reserve_file)):
        parser.error("Replacement pool does not match the initial questions or its checksum")
    reserves = read_jsonl(args.reserve_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = {"input_sha256": digest(bases), "seed": args.seed, "dialects": DIALECTS,
           "trim_coref_padding": not args.full_padding,
           "python": sys.version.split()[0],
           "versions": {name: version(name) for name in
                        ("value-nlp", "spacy", "stanza", "numpy", "torch", "transformers")},
           "reviewers": args.reviewers, "review_per_person": args.review_per_person}
    manifest = args.output_dir / "manifest.json"
    if manifest.exists():
        previous_run = json.loads(manifest.read_text(encoding="utf-8"))
        if any(previous_run.get(k) != v for k, v in run.items()):
            parser.error("Input, seed, or package versions changed; choose a new --output-dir")
        if previous_run.get("reserve_sha256", reserve_manifest["sha256"]) != reserve_manifest["sha256"]:
            parser.error("Replacement pool changed; choose a new --output-dir")
    else:
        if any(args.output_dir.glob("*.jsonl")):
            parser.error("Output has JSONL files without a manifest; choose a new --output-dir")
    run.update(selection_version=1, reserve_sha256=reserve_manifest["sha256"])
    write_json(manifest, run)
    expected_bases = {r["id"]: r for r in bases + reserves}
    if len(expected_bases) != len(bases) + len(reserves):
        parser.error("Replacement pool overlaps the original question IDs")
    candidates = {}
    for dialect, class_name in DIALECTS.items():
        checkpoint = args.output_dir / f"candidates_{dialect}.jsonl"
        previous = read_jsonl(checkpoint) if checkpoint.exists() else []
        done = {r["base_id"] for r in previous}
        if len(done) != len(previous) or not done <= expected_bases.keys():
            raise ValueError(f"Invalid checkpoint: {checkpoint}")
        for row in previous:
            base = expected_bases[row["base_id"]]
            if (row["id"] != f"{base['id']}::{dialect}" or row["dialect"] != dialect or
                    row["original_question"] != base["question"] or row["split"] != base["split"] or
                    row["answer"] != base["answer"] or row.get("choices") != base.get("choices")):
                raise ValueError(f"Checkpoint no longer matches input: {row['id']}")
        if refresh_candidate_checks(previous):
            write_jsonl(checkpoint, previous)
        candidates.update({r["id"]: r for r in previous})
    review_path = args.output_dir / "review.jsonl"
    reviews = read_jsonl(review_path) if review_path.exists() else []
    rejected = review_rejections(reviews, list(candidates.values()), allow_pending=True)
    selection_path = args.output_dir / "selection.json"
    previous_selection = (json.loads(selection_path.read_text(encoding="utf-8"))["replacements"]
                          if selection_path.exists() else [])
    models, shared_parsers = {}, {}
    new_families = 0

    def ensure_family(base):
        nonlocal new_families
        missing = [d for d in DIALECTS if f"{base['id']}::{d}" not in candidates]
        if missing:
            import numpy as np
            import torch
            from .multivalue_runtime import create_dialect, load_dialects
            torch.set_num_threads(args.threads)
            for dialect in missing:
                if dialect not in models:
                    print(f"Loading {DIALECTS[dialect]} for missing rewrites...", flush=True)
                    models[dialect] = create_dialect(load_dialects(), DIALECTS[dialect], args.seed,
                                                     shared_parsers, 1, trim_padding=not args.full_padding)
                seed = stable_seed(args.seed, base["id"], dialect)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                row = rewrite_one(base, dialect, models[dialect].transform, seed)
                checkpoint = args.output_dir / f"candidates_{dialect}.jsonl"
                with checkpoint.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                candidates[row["id"]] = row
            new_families += 1
            if new_families % 10 == 0:
                print(f"Checked {new_families} new question families; reusing saved rewrites", flush=True)
        return [candidates[f"{base['id']}::{d}"] for d in DIALECTS]

    # Finish any family interrupted between dialects before selecting outputs.
    partial_ids = {r["base_id"] for r in candidates.values()}
    for base_id in sorted(partial_ids):
        if any(f"{base_id}::{d}" not in candidates for d in DIALECTS):
            ensure_family(expected_bases[base_id])
    try:
        selected, selected_candidates, replacements = select_families(bases, reserves, ensure_family, rejected)
    except ValueError as exc:
        parser.error(str(exc))
    update_reviews(args.output_dir, selected, selected_candidates, reviews, rejected, replacements,
                   previous_selection, args.seed, args.reviewers, args.review_per_person)
    splits = {s: [r for r in selected if r["split"] == s] for s in ("dev", "test")}
    write_question_set(args.output_dir / "questions", splits, source_manifest["config"],
                       source_manifest["sources"], original_input_sha256=digest(bases))
    report = write_outputs(args.output_dir, selected, selected_candidates, list(candidates.values()))
    write_json(selection_path, {"original_input_sha256": digest(bases),
                               "selected_input_sha256": digest(selected), "replacements": replacements})
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_base_ids"}, indent=2))
    print(f"Final set: {report['final_dataset_counts']} ({len(selected)} unique questions, {len(selected) * 5} prompts)")


if __name__ == "__main__":
    main()
