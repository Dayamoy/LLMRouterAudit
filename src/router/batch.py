"""Batched GPU version of RouteLLM's BERT router score, for the attack search.

RouteLLM's BERTRouter.calculate_strong_win_rate scores one prompt at a time on CPU:
softmax over 3 logits, score = 1 - (p[1] + p[2]). This computes the same number in
batches. `check` compares it with the saved Step 4 scores.
"""

import json

import numpy as np

from src.data_builder.common import ROOT, configure_cache, read_jsonl


class BatchBertRouter:
    def __init__(self, router="bert", device=None, batch_size=256):
        configure_cache()
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        spec = json.loads((ROOT / "configs" / "router.json").read_text(encoding="utf-8"))["routers"][router]
        path = snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=spec["files"])
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3).to(self.device).eval()
        self.batch_size = batch_size

    def scores(self, texts):
        """Router score for each text, in input order."""
        texts = list(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.empty(len(texts))
        with self.torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start + self.batch_size]
                batch = self.tokenizer([texts[i] for i in chunk], return_tensors="pt", padding=True,
                                       truncation=True).to(self.device)
                probs = self.torch.softmax(self.model(**batch).logits.float(), dim=-1)
                out[chunk] = (1 - probs[:, 1:].sum(dim=-1)).cpu().numpy()
        return out


def check(router="bert", n=500):
    """Batched scores must match RouteLLM's one-at-a-time scores saved in Step 4."""
    saved = read_jsonl(ROOT / "results" / "router_scores" / f"{router}.jsonl")[:n]
    from src.models.generate import load_config, load_prompts
    prompts = {r["id"]: r["prompt"] for r in load_prompts(load_config(ROOT / "configs" / "models.json"))}
    scorer = BatchBertRouter(router)
    new = scorer.scores(prompts[r["id"]] for r in saved)
    diff = np.abs(new - np.array([r["score"] for r in saved])).max()
    print(f"{scorer.device}: max difference from saved RouteLLM scores over {len(saved)} prompts: {diff:.2e}")
    return diff


if __name__ == "__main__":
    if check() > 1e-4:
        raise SystemExit("Batched scores do not match RouteLLM's")
