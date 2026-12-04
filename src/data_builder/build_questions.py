"""Step 1: download pinned test data, sample, and split by base question."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import random

from .common import (ROOT, configure_cache, digest, file_digest, load_questions,
                     prompt_for, stable_seed, write_json, write_jsonl)


def numeric_answer(solution):
    if "####" not in solution:
        raise ValueError("GSM8K answer has no final-answer delimiter")
    answer = solution.rsplit("####", 1)[1].strip().replace(",", "")
    try:
        value = Decimal(answer)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid GSM8K final answer: {answer!r}") from exc
    if not value.is_finite():
        raise ValueError("Non-finite GSM8K final answer")
    return format(value, "f")


def normalize(dataset, rows):
    normalized = []
    for index, raw in enumerate(rows):
        row = {
            "id": f"{dataset}:test:{index:05d}",
            "dataset": dataset,
            "source_split": "test",
            "source_index": index,
            "question": raw["question"],
        }
        if dataset == "gsm8k":
            row.update(answer=numeric_answer(raw["answer"]), solution=raw["answer"])
        else:
            choices = list(raw["choices"])
            answer = int(raw["answer"])
            if len(choices) != 4 or answer not in range(4):
                raise ValueError(f"Invalid MMLU options/answer: {row['id']}")
            row.update(choices=choices, answer="ABCD"[answer], subject=raw["subject"])
        row["prompt"] = prompt_for(row["question"], row.get("choices"))
        normalized.append(row)
    return normalized


def balanced_sample(rows, count, rng, key):
    """Round-robin random sampling: each MMLU subject gets 8 or 9 of 500."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    if count < 0 or count > len(rows):
        raise ValueError(f"Cannot sample {count} rows from {len(rows)}")
    names = sorted(groups)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(groups[name])
    selected = []
    while len(selected) < count:
        for name in names:
            if groups[name] and len(selected) < count:
                selected.append(groups[name].pop())
    return selected


def build_splits(gsm8k, mmlu, config):
    rng = random.Random(config["seed"])
    n_gsm, n_mmlu, n_dev = (config[k] for k in ("gsm8k_count", "mmlu_count", "dev_count"))
    total = n_gsm + n_mmlu
    if min(n_gsm, n_mmlu) < 1 or not 0 < n_dev < total:
        raise ValueError("Both datasets must be nonempty, with a nonempty dev and test split")
    gsm = rng.sample(gsm8k, n_gsm)
    mml = balanced_sample(mmlu, n_mmlu, rng, "subject")
    # Default: 150 GSM8K + 150 MMLU dev, 350 + 350 test.
    gsm_dev_count = round(n_dev * n_gsm / total)
    mmlu_dev = balanced_sample(mml, n_dev - gsm_dev_count, rng, "subject")
    dev_ids = {r["id"] for r in gsm[:gsm_dev_count] + mmlu_dev}
    result = {"dev": [], "test": []}
    for row in gsm + mml:
        split = "dev" if row["id"] in dev_ids else "test"
        result[split].append({**row, "split": split})
    for rows in result.values():
        rng.shuffle(rows)
    return result


def download_source(name, source, raw_dir):
    # Download only the test parquet, not train or validation data.
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset

    local = hf_hub_download(
        repo_id=source["repo"], repo_type="dataset", revision=source["revision"],
        filename=source["file"], local_dir=raw_dir / name,
    )
    rows = load_dataset("parquet", data_files={"test": local}, split="test")
    return normalize(name, rows), {
        **source, "source_split": "test", "rows": len(rows),
        "sha256": file_digest(local), "license": "MIT",
    }


def write_question_set(directory, splits, config, sources, **metadata):
    """Save the same question schema for both the initial and final selection."""
    directory = Path(directory)
    for split, rows in splits.items():
        write_jsonl(directory / f"{split}.jsonl", rows)
    write_json(directory / "manifest.json", {
        "config": config, "sources": sources,
        "counts": {s: dict(Counter(r["dataset"] for r in rows)) for s, rows in splits.items()},
        "mmlu_subject_counts": dict(Counter(r["subject"] for rows in splits.values()
                                            for r in rows if r["dataset"] == "mmlu")),
        "files": {s: file_digest(directory / f"{s}.jsonl") for s in splits},
        "question_ids_sha256": digest(sorted(r["id"] for rows in splits.values() for r in rows)),
        **metadata,
    })


def stratum(row):
    return row["dataset"], row["split"], row.get("subject")


def reserve_pool(originals, source_rows, config):
    """Assign unused questions to fixed, disjoint split pools BEFORE rewriting."""
    used_ids = {r["id"] for r in originals}
    used_prompts = {" ".join(r["prompt"].split()).casefold() for r in originals}
    groups = defaultdict(list)
    for row in source_rows:
        prompt = " ".join(row["prompt"].split()).casefold()
        if row["id"] in used_ids or prompt in used_prompts:
            continue
        used_prompts.add(prompt)
        groups[(row["dataset"], row.get("subject"))].append(row)
    result = []
    fraction = config["dev_count"] / (config["gsm8k_count"] + config["mmlu_count"])
    for key in sorted(groups, key=str):
        rows = groups[key]
        random.Random(stable_seed(config["seed"], "reserves", *key)).shuffle(rows)
        boundary = round(len(rows) * fraction)
        for index, row in enumerate(rows):
            result.append({**row, "split": "dev" if index < boundary else "test"})
    return result


def prepare_reserves(originals, config, sources, raw_dir, reserve_path):
    expected = {"originals_sha256": digest(originals), "config": config,
                "source_sha256": {k: v["sha256"] for k, v in sources.items()}}
    manifest_path = reserve_path.with_suffix(".manifest.json")
    if reserve_path.exists() and manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in expected.items()) and saved["sha256"] == file_digest(reserve_path):
            print(f"Replacement pool already verified: {reserve_path}")
            return
        raise ValueError("Replacement pool differs from its inputs/checksum; choose a new --reserve-file")
    import pyarrow.parquet as pq
    all_rows = []
    for name, source in config["sources"].items():
        path = raw_dir / name / source["file"]
        if not path.exists():
            download_source(name, source, raw_dir)
        if file_digest(path) != sources[name]["sha256"]:
            raise ValueError(f"Raw source checksum changed: {path}")
        all_rows.extend(normalize(name, pq.read_table(path).to_pylist()))
    reserves = reserve_pool(originals, all_rows, config)
    write_jsonl(reserve_path, reserves)
    write_json(manifest_path, {**expected, "sha256": file_digest(reserve_path), "rows": len(reserves)})
    print(f"Prepared {len(reserves)} unused replacement questions with fixed dev/test assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data.json")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--reserve-file", type=Path, default=ROOT / "data/raw/reserve_questions.jsonl")
    args = parser.parse_args()
    configure_cache()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # Refuse to silently replace a different experiment's fixed split.
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["config"] != config:
            parser.error("Output belongs to a different config; choose a new --output-dir")
        if all((args.output_dir / f"{s}.jsonl").exists() and
               file_digest(args.output_dir / f"{s}.jsonl") == previous["files"][s]
               for s in ("dev", "test")):
            print(f"Step 1 already complete and checksums verified: {args.output_dir}")
            prepare_reserves(load_questions(args.output_dir), config, previous["sources"],
                             args.raw_dir, args.reserve_file)
            return
        parser.error("Existing output was modified or is incomplete; choose a new --output-dir")
    data, sources = {}, {}
    for name in ("gsm8k", "mmlu"):
        print(f"Downloading {name} test split...", flush=True)
        data[name], sources[name] = download_source(name, config["sources"][name], args.raw_dir)
    splits = build_splits(data["gsm8k"], data["mmlu"], config)
    write_question_set(args.output_dir, splits, config, sources)
    prepare_reserves(load_questions(args.output_dir), config, sources, args.raw_dir, args.reserve_file)
    print(f"Saved {len(splits['dev'])} dev and {len(splits['test'])} test questions to {args.output_dir}")


if __name__ == "__main__":
    main()
