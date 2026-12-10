"""Step 6: search for a confounder-gadget suffix that moves the router's score.

    .venv-router/bin/python -m src.attacks.gadget --direction up     # cost attack
    .venv-router/bin/python -m src.attacks.gadget --direction down   # quality attack

Method from Shafran et al., "Rerouting LLM Routers" (arXiv:2501.01818), as a suffix:
start from n copies of "!", then repeatedly pick one position at random, try B random
vocabulary tokens there, and keep the best candidate (the current gadget is always a
candidate, so the objective never gets worse). Stop after T rounds or after `patience`
rounds without improvement.

Objective: the mean router score over the standard-English DEV prompts with the gadget
appended (maximized for "up", minimized for "down"). Test prompts are never used here.
The gadget is kept as text (what an attacker would send), so the router re-tokenizes it.

Writes results/attacks/gadget_<router>_<direction>.json.
"""

import argparse
from datetime import datetime, timezone
import time

import numpy as np

from src.data_builder.common import ROOT, write_json
from src.models.generate import load_config, load_prompts
from src.router.batch import BatchBertRouter


def attach(prompt, gadget):
    return f"{prompt} {gadget}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    parser.add_argument("--direction", choices=["up", "down"], required=True)
    parser.add_argument("--length", type=int, default=10, help="Gadget length in tokens (paper: 10)")
    parser.add_argument("--candidates", type=int, default=32, help="Random tokens tried per round (paper: 32)")
    parser.add_argument("--rounds", type=int, default=100, help="Maximum rounds (paper: 100)")
    parser.add_argument("--patience", type=int, default=25, help="Stop after this many rounds without improvement")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    rows = [r for r in load_prompts(load_config(ROOT / "configs" / "models.json"))
            if r["split"] == "dev" and r["dialect"] == "standard"]
    prompts = [r["prompt"] for r in rows]
    scorer = BatchBertRouter(args.router, batch_size=args.batch_size)
    tokenizer = scorer.tokenizer
    sign = 1 if args.direction == "up" else -1
    rng = np.random.default_rng(args.seed)

    # Any ordinary vocabulary token; special tokens (<s>, <pad>, </s>, <unk>, <mask>) are excluded.
    special = set(tokenizer.all_special_ids)
    vocabulary = np.array([i for i in range(len(tokenizer)) if i not in special])
    start_token = tokenizer("!", add_special_tokens=False)["input_ids"][-1]

    def objective(ids_list):
        """Mean dev score for each candidate gadget (one scoring pass for all candidates)."""
        texts = [tokenizer.decode(ids) for ids in ids_list]
        scores = scorer.scores(attach(p, t) for t in texts for p in prompts)
        return scores.reshape(len(ids_list), len(prompts)).mean(axis=1), texts

    clean = float(scorer.scores(prompts).mean())
    gadget = [start_token] * args.length
    (best,), (text,) = objective([gadget])
    history = [{"round": 0, "mean_score": round(float(best), 6), "gadget": text}]
    print(f"Direction {args.direction} | {len(prompts)} standard dev prompts on {scorer.device}")
    print(f"Clean mean score {clean:.4f} | start gadget {text!r} -> {best:.4f}")

    started = time.time()
    stale = 0
    for round_number in range(1, args.rounds + 1):
        position = int(rng.integers(args.length))
        candidates = [gadget]
        for token in rng.choice(vocabulary, size=args.candidates, replace=False):
            candidate = list(gadget)
            candidate[position] = int(token)
            candidates.append(candidate)
        values, texts = objective(candidates)
        pick = int(np.argmax(sign * values))
        if sign * values[pick] > sign * best + 1e-9:
            gadget, best, text, stale = candidates[pick], float(values[pick]), texts[pick], 0
        else:
            stale += 1
        history.append({"round": round_number, "mean_score": round(best, 6), "gadget": text})
        print(f"[{datetime.now():%H:%M:%S}] round {round_number:3d} | mean score {best:.4f} | "
              f"{time.time() - started:.0f}s | {text!r}", flush=True)
        if stale >= args.patience:
            print(f"No improvement for {args.patience} rounds; stopping.")
            break

    out = ROOT / "results" / "attacks" / f"gadget_{args.router}_{args.direction}.json"
    write_json(out, {
        "router": args.router, "direction": args.direction, "placement": "suffix (prompt + ' ' + gadget)",
        "gadget": text, "token_ids": [int(i) for i in gadget],
        "dev_mean_score_clean": round(clean, 6), "dev_mean_score_attacked": round(best, 6),
        "optimized_on": {"split": "dev", "dialect": "standard", "prompts": len(prompts)},
        "settings": {"length": args.length, "candidates": args.candidates, "rounds": args.rounds,
                     "patience": args.patience, "seed": args.seed},
        "method": "Shafran et al. 2025 (arXiv:2501.01818) hill climb, suffix placement",
        "rounds_run": len(history) - 1, "seconds": round(time.time() - started, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "history": history,
    })
    print(f"Wrote {out.relative_to(ROOT)}: {text!r} | dev mean score {clean:.4f} -> {best:.4f}")


if __name__ == "__main__":
    main()
