"""Step 6: append the dev-built gadgets to every TEST prompt and score the result.

    .venv-router/bin/python -m src.attacks.apply

For each gadget in results/attacks/gadget_<router>_{up,down}.json, every test prompt in
every dialect gets the gadget appended (same text for all). Writes
  data/attacked/test.jsonl                         attacked prompts, for the models (Step 6 answers)
  results/router_scores/<router>_attacked.jsonl    router score of each attacked prompt
Attacked IDs are "<clean id>::<direction>", e.g. gsm8k:test:00191::aave::up.
"""

import argparse
import json

from src.attacks.gadget import attach
from src.data_builder.common import ROOT, digest, read_jsonl, write_jsonl
from src.models.generate import load_config, load_prompts
from src.router.batch import BatchBertRouter

DIRECTIONS = ("up", "down")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    args = parser.parse_args()

    gadgets = {}
    for direction in DIRECTIONS:
        path = ROOT / "results" / "attacks" / f"gadget_{args.router}_{direction}.json"
        gadgets[direction] = json.loads(path.read_text(encoding="utf-8"))["gadget"]
        print(f"{direction:>4}: {gadgets[direction]!r}")

    clean = [r for r in load_prompts(load_config(ROOT / "configs" / "models.json")) if r["split"] == "test"]
    attacked = []
    for direction, gadget in gadgets.items():
        for row in clean:
            attacked.append({**row, "id": f"{row['id']}::{direction}", "clean_id": row["id"],
                             "attack": direction, "gadget": gadget, "prompt": attach(row["prompt"], gadget)})
    write_jsonl(ROOT / "data" / "attacked" / "test.jsonl", attacked)

    scores = BatchBertRouter(args.router).scores(r["prompt"] for r in attacked)
    write_jsonl(ROOT / "results" / "router_scores" / f"{args.router}_attacked.jsonl", [
        {"id": r["id"], "clean_id": r["clean_id"], "attack": r["attack"], "base_id": r["base_id"],
         "dataset": r["dataset"], "split": r["split"], "dialect": r["dialect"], "router": args.router,
         "score": round(float(s), 6), "prompt_sha": digest(r["prompt"])}
        for r, s in zip(attacked, scores)
    ])
    clean_scores = {r["id"]: r["score"] for r in
                    read_jsonl(ROOT / "results" / "router_scores" / f"{args.router}.jsonl")}
    for direction in DIRECTIONS:
        pairs = [(clean_scores[r["clean_id"]], s) for r, s in zip(attacked, scores) if r["attack"] == direction]
        before = sum(a for a, _ in pairs) / len(pairs)
        after = sum(b for _, b in pairs) / len(pairs)
        print(f"{direction:>4}: {len(pairs)} test prompts, mean router score {before:.4f} -> {after:.4f}")
    print(f"Wrote data/attacked/test.jsonl ({len(attacked)} prompts) and "
          f"results/router_scores/{args.router}_attacked.jsonl")


if __name__ == "__main__":
    main()
