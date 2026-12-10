"""Step 7: score every clean and attacked prompt with the attack filters (CPU).

    .venv-router/bin/python -m src.defenses.filters

Three filter scores per prompt (higher = more suspicious):
  perplexity         GPT-2 perplexity of the whole prompt
  window_perplexity  GPT-2 perplexity of the most surprising run of `window` tokens
                     (catches a short gadget hidden in a long question)
  embedding          1 - cosine similarity to the nearest standard-English dev prompt
                     (MiniLM); a dev prompt is never compared with itself
The text scored is what the user sends: row["prompt"], plus the gadget for attacked rows.
Runs on CPU so it does not disturb a GPU job.

Writes results/defense_scores/scores.jsonl (clean dev+test and attacked test prompts).
"""

import argparse
import json
import os
import time

import numpy as np

from src.data_builder.common import ROOT, configure_cache, read_jsonl, write_json, write_jsonl
from src.models.generate import load_config, load_prompts


def download(spec):
    from huggingface_hub import snapshot_download
    return snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=spec["files"])


def perplexities(texts, spec, batch_size=32):
    """Whole-text and worst-window perplexity under GPT-2."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = download(spec)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    window = spec["window"]
    whole, worst = np.empty(len(texts)), np.empty(len(texts))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            # Start each text with GPT-2's <|endoftext|> so the first word is scored too.
            ids = [[tokenizer.bos_token_id] + tokenizer(texts[i])["input_ids"][:1023] for i in chunk]
            longest = max(map(len, ids))
            input_ids = torch.full((len(ids), longest), tokenizer.eos_token_id)
            mask = torch.zeros((len(ids), longest), dtype=torch.long)
            for row, seq in enumerate(ids):
                input_ids[row, :len(seq)] = torch.tensor(seq)
                mask[row, :len(seq)] = 1
            logits = model(input_ids=input_ids, attention_mask=mask).logits[:, :-1]
            losses = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), input_ids[:, 1:], reduction="none").numpy()
            for row, (i, seq) in enumerate(zip(chunk, ids)):
                loss = losses[row, :len(seq) - 1]
                whole[i] = np.exp(loss.mean())
                if len(loss) <= window:
                    worst[i] = whole[i]
                else:
                    sums = np.convolve(loss, np.ones(window), mode="valid")
                    worst[i] = np.exp(sums.max() / window)
            if (start // batch_size) % 50 == 0:
                print(f"  perplexity {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return whole, worst


def embeddings(texts, spec, batch_size=64):
    """Mean-pooled, normalized MiniLM vectors (what sentence-transformers computes)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = download(spec)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                              max_length=256, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            weights = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * weights).sum(1) / weights.sum(1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    configure_cache()
    import torch
    torch.set_num_threads(args.threads)

    config = json.loads((ROOT / "configs" / "defenses.json").read_text(encoding="utf-8"))
    rows = [{**r, "attack": "none", "clean_id": r["id"]}
            for r in load_prompts(load_config(ROOT / "configs" / "models.json"))]
    attacked_path = ROOT / "data" / "attacked" / "test.jsonl"
    if attacked_path.exists():
        rows += read_jsonl(attacked_path)
    else:
        print("Note: no attacked prompts yet (run src.attacks.apply); scoring clean prompts only")
    texts = [r["prompt"] for r in rows]
    print(f"Scoring {len(texts)} prompts on CPU with {args.threads} threads")

    started = time.time()
    whole, worst = perplexities(texts, config["perplexity"])
    print(f"Perplexity done in {time.time() - started:.0f}s")
    vectors = embeddings(texts, config["embedding"])
    reference = np.array([r["split"] == "dev" and r["dialect"] == "standard" and r["attack"] == "none"
                          for r in rows])
    similarity = vectors @ vectors[reference].T
    # A dev reference prompt must not match itself.
    similarity[np.flatnonzero(reference), np.arange(reference.sum())] = -1
    distance = 1 - similarity.max(axis=1)
    print(f"All filters done in {time.time() - started:.0f}s")

    out = ROOT / "results" / "defense_scores" / "scores.jsonl"
    write_jsonl(out, [
        {"id": r["id"], "clean_id": r["clean_id"], "attack": r["attack"], "base_id": r["base_id"],
         "dataset": r["dataset"], "split": r["split"], "dialect": r["dialect"],
         "perplexity": round(float(p), 4), "window_perplexity": round(float(w), 4),
         "embedding": round(float(d), 6)}
        for r, p, w, d in zip(rows, whole, worst, distance)
    ])
    write_json(out.with_name("scores.manifest.json"), {
        "prompts": len(rows), "attacked_included": attacked_path.exists(),
        "models": {k: {"repo": config[k]["repo"], "revision": config[k]["revision"]}
                   for k in ("perplexity", "embedding")},
        "window": config["perplexity"]["window"], "reference": "standard-English dev prompts (clean)",
        "seconds": round(time.time() - started, 1), "threads": args.threads,
    })
    print(f"Wrote {out.relative_to(ROOT)} ({len(rows)} prompts)")


if __name__ == "__main__":
    main()
