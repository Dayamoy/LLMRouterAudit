"""Shared, dependency-free data utilities."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIALECTS = {
    "aave": "AfricanAmericanVernacular",
    "indian": "IndianDialect",
    "singapore": "ColloquialSingaporeDialect",
    "appalachian": "AppalachianDialect",
}


def configure_cache():
    # Set these before importing NLP libraries. Assets live outside the venvs
    # so reinstalling an environment does not delete the downloaded data.
    cache = ROOT / ".cache"
    for name, directory in {
        "HF_HOME": cache / "huggingface",
        "HF_DATASETS_CACHE": cache / "huggingface" / "datasets",
        "NLTK_DATA": cache / "nltk_data",
        "STANZA_RESOURCES_DIR": cache / "stanza_resources",
        "TORCH_HOME": cache / "torch",
        "XDG_CACHE_HOME": cache,
    }.items():
        os.environ.setdefault(name, str(directory))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(seed, *parts):
    return int(digest([seed, *parts])[:8], 16)


def prompt_for(question, choices=None):
    if choices is None:
        return question
    return question + "\n\n" + "\n".join(
        f"{letter}. {choice}" for letter, choice in zip("ABCD", choices)
    )


def load_questions(directory):
    rows = []
    for split in ("dev", "test"):
        for row in read_jsonl(Path(directory) / f"{split}.jsonl"):
            if row["split"] != split:
                raise ValueError(f"Wrong split for {row['id']}")
            rows.append(row)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Question IDs overlap or are duplicated")
    return rows
