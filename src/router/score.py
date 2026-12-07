"""Step 4: score every dialect prompt with a pretrained RouteLLM router.

Run from the repo root with the router environment:
    .venv-router/bin/python -m src.router.score --router bert

The router reads only the user's text (row["prompt"]: the question, plus the A-D options
for MMLU), not the "Answer: ..." instruction added for grading. It returns RouteLLM's
"strong win rate": the predicted chance that the strong model's answer is better.
No routing decision is made here; thresholds are chosen in Step 5.

Writes results/router_scores/<router>.jsonl (one row per prompt) and <router>.manifest.json.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import time

from src.data_builder.common import ROOT, configure_cache, digest, file_digest, write_json, write_jsonl
from src.models.generate import input_files, load_prompts

MODELS_CONFIG = ROOT / "configs" / "models.json"


def load_router(name, spec):
    """Download the pinned checkpoint and build RouteLLM's own router class around it."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=spec["files"])
    # routellm creates an OpenAI client when imported. Only the mf and sw_ranking routers
    # use it; this placeholder lets the import succeed and is never sent anywhere.
    os.environ.setdefault("OPENAI_API_KEY", "unused-by-local-routers")
    from routellm.routers.routers import BERTRouter

    if name == "bert":
        return BERTRouter(checkpoint_path=path)
    raise ValueError(f"Router {name!r} is not set up yet")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    parser.add_argument("--config", default=str(ROOT / "configs" / "router.json"))
    parser.add_argument("--limit", type=int, help="Smoke test: only the first N question families")
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1), help="CPU threads")
    args = parser.parse_args()

    configure_cache()
    import routellm  # noqa: F401  (import check before the slow download)
    import torch
    import transformers
    from importlib.metadata import version

    torch.set_num_threads(args.threads)
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    spec = config["routers"][args.router]
    models_config = json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))
    files = input_files(models_config)
    rows = load_prompts(models_config, args.limit)
    out_dir = ROOT / config["output_dir"] / ("smoke" if args.limit else "")
    out_path = out_dir / f"{args.router}.jsonl"
    print(f"Inputs: {', '.join(str(path.relative_to(ROOT)) for path in files)}")
    print(f"Router {args.router}: {spec['repo']}@{spec['revision'][:8]} | {len(rows)} prompts | "
          f"CPU, {args.threads} threads")

    started = time.time()
    router = load_router(args.router, spec)
    print(f"Loaded in {time.time() - started:.0f}s")

    truncated = 0
    scored = []
    loop_started = time.time()
    for position, row in enumerate(rows, start=1):
        text = row["prompt"]
        if len(router.tokenizer(text)["input_ids"]) > router.tokenizer.model_max_length:
            truncated += 1
        score = float(router.calculate_strong_win_rate(text))
        scored.append({
            "id": row["id"], "base_id": row["base_id"], "dataset": row["dataset"], "split": row["split"],
            "dialect": row["dialect"], "router": args.router, "score": round(score, 6),
            "prompt_sha": digest(text),
        })
        if position % 500 == 0 or position == len(rows):
            elapsed = time.time() - loop_started
            print(f"[{datetime.now():%H:%M:%S}] {position}/{len(rows)} scored | {elapsed:.0f}s so far, "
                  f"about {elapsed / position * (len(rows) - position):.0f}s left", flush=True)

    write_jsonl(out_path, scored)
    write_json(out_dir / f"{args.router}.manifest.json", {
        "router": args.router, "checkpoint": {"repo": spec["repo"], "revision": spec["revision"]},
        "scored_text": "row['prompt'] (question, plus options for MMLU); no grading instruction",
        "score": "RouteLLM calculate_strong_win_rate: predicted chance the strong model's answer is better",
        "prompts": len(scored), "truncated_to_max_length": truncated, "limit": args.limit,
        "inputs": {str(path.relative_to(ROOT)): file_digest(path) for path in files},
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1), "device": "cpu", "threads": args.threads,
        "python": platform.python_version(),
        "versions": {"routellm": version("routellm"), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "output_sha256": file_digest(out_path),
    })
    print(f"Wrote {out_path.relative_to(ROOT)} ({len(scored)} scores, {truncated} truncated)")


if __name__ == "__main__":
    main()
