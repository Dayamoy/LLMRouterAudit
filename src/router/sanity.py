"""Step 4 check: do the router's scores mean anything for our Qwen 3B / 32B pair?

    .venv-router/bin/python -m src.router.sanity --router bert

Joins results/router_scores/<router>.jsonl with the Step 3 answer table. No threshold
and no routing decision: it only asks
  1. How are the scores spread?
  2. Do prompts the weak model got wrong get higher scores? (AUC: 0.5 = no better than
     a coin flip, 1.0 = every wrong prompt scores above every right one)
Uses all 5,000 prompts; nothing here is tuned. Dialect comparisons are left to Step 5.

Writes results/metrics/router_sanity_<router>.json and two figures in results/figures/.
"""

import argparse

import numpy as np

from src.data_builder.common import ROOT, read_jsonl, write_json

DATASETS = ("all", "gsm8k", "mmlu")
TITLES = {"all": "All prompts", "gsm8k": "GSM8K (math)", "mmlu": "MMLU (multiple choice)"}
# Validated categorical pair (dataviz reference palette, slots 1 and 2) and neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def auc(scores, labels):
    """Chance that a random label-1 prompt outscores a random label-0 prompt (ties count half)."""
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    positives = labels.sum()
    negatives = len(labels) - positives
    return (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def bootstrap_auc(scores, labels, families, reps=1000, seed=42):
    """95% interval, resampling whole question families: the 5 dialect versions move together."""
    rng = np.random.default_rng(seed)
    unique, index = np.unique(families, return_inverse=True)
    members = [np.flatnonzero(index == i) for i in range(len(unique))]
    values = []
    for _ in range(reps):
        picked = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        if 0 < labels[picked].sum() < len(picked):
            values.append(auc(scores[picked], labels[picked]))
    low, high = np.percentile(values, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def load(router, smoke=False):
    score_dir = ROOT / "results" / "router_scores" / ("smoke" if smoke else "")
    scores = {r["id"]: r for r in read_jsonl(score_dir / f"{router}.jsonl")}
    answers = {}
    for row in read_jsonl(ROOT / "results" / "answers" / "answer_table.jsonl"):
        answers.setdefault(row["id"], {})[row["role"]] = row["correct"]
    missing = set(scores) - set(answers) if smoke else set(scores) ^ set(answers)
    if missing:
        raise ValueError(f"{len(missing)} prompts are in only one of the score file and the answer table")
    rows = []
    for prompt_id, s in scores.items():
        rows.append({**s, "weak_correct": answers[prompt_id]["weak"], "strong_correct": answers[prompt_id]["strong"]})
    return rows


def columns(rows):
    return (np.array([r["score"] for r in rows]),
            np.array([not r["weak_correct"] for r in rows], dtype=int),
            np.array([(not r["weak_correct"]) and r["strong_correct"] for r in rows], dtype=int),
            np.array([r["base_id"] for r in rows]))


def deciles(rows):
    """Sort prompts by score and cut into 10 equal groups, lowest scores first."""
    ordered = sorted(rows, key=lambda r: r["score"])
    out = []
    for number, group in enumerate(np.array_split(np.arange(len(ordered)), 10), start=1):
        chunk = [ordered[i] for i in group]
        out.append({
            "decile": number, "n": len(chunk),
            "score_min": round(chunk[0]["score"], 4), "score_max": round(chunk[-1]["score"], 4),
            "weak_accuracy": round(float(np.mean([r["weak_correct"] for r in chunk])), 4),
            "strong_accuracy": round(float(np.mean([r["strong_correct"] for r in chunk])), 4),
        })
    return out


def summarize(rows):
    result = {}
    for name in DATASETS:
        subset = [r for r in rows if name == "all" or r["dataset"] == name]
        scores, weak_wrong, strong_helps, families = columns(subset)
        quantiles = np.percentile(scores, [0, 10, 25, 50, 75, 90, 100])
        result[name] = {
            "n": len(subset),
            "score": {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4),
                      **{f"p{q}": round(float(v), 4) for q, v in zip((0, 10, 25, 50, 75, 90, 100), quantiles)}},
            "mean_score_weak_right": round(float(scores[weak_wrong == 0].mean()), 4),
            "mean_score_weak_wrong": round(float(scores[weak_wrong == 1].mean()), 4),
            "weak_wrong": int(weak_wrong.sum()),
            "auc_weak_wrong": round(float(auc(scores, weak_wrong)), 4),
            "auc_weak_wrong_ci95": bootstrap_auc(scores, weak_wrong, families),
            "strong_helps": int(strong_helps.sum()),
            "auc_strong_helps": round(float(auc(scores, strong_helps)), 4),
            "auc_strong_helps_ci95": bootstrap_auc(scores, strong_helps, families),
            "deciles": deciles(subset),
        }
    return result


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_histograms(rows, summary, router, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores_all = np.array([r["score"] for r in rows])
    bins = np.linspace(scores_all.min(), scores_all.max(), 31)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    for ax, name in zip(axes, DATASETS):
        subset = [r for r in rows if name == "all" or r["dataset"] == name]
        right = [r["score"] for r in subset if r["weak_correct"]]
        wrong = [r["score"] for r in subset if not r["weak_correct"]]
        style(ax)
        # Density, so the smaller "wrong" group is comparable in shape; thin edge gaps between bars.
        ax.hist(right, bins=bins, density=True, color=BLUE, alpha=0.55, edgecolor="white", linewidth=1,
                label=f"Weak model right (n={len(right)})")
        ax.hist(wrong, bins=bins, density=True, color=ORANGE, alpha=0.55, edgecolor="white", linewidth=1,
                label=f"Weak model wrong (n={len(wrong)})")
        for values, color, label in ((right, BLUE, "mean, right"), (wrong, ORANGE, "mean, wrong")):
            ax.axvline(np.mean(values), color=color, linewidth=2, linestyle="--")
        s = summary[name]
        ax.set_title(f"{TITLES[name]}\nAUC {s['auc_weak_wrong']:.2f} "
                     f"(95% CI {s['auc_weak_wrong_ci95'][0]:.2f}-{s['auc_weak_wrong_ci95'][1]:.2f})",
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Router score (predicted strong win rate)", color=INK_2, fontsize=9)
    axes[0].set_ylabel("Share of prompts (density)", color=INK_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [label.split(" (n=")[0] for label in labels], frameon=False, fontsize=9,
               labelcolor=INK, loc="lower center", ncol=2)
    fig.suptitle(f"{router.upper()} router: score spread, split by whether the weak model (Qwen2.5-3B) "
                 f"was right. Dashed lines = group means.", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_deciles(summary, router, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, name in zip(axes, DATASETS):
        table = summary[name]["deciles"]
        x = [d["decile"] for d in table]
        weak = [100 * d["weak_accuracy"] for d in table]
        strong = [100 * d["strong_accuracy"] for d in table]
        style(ax)
        ax.plot(x, strong, color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label="Strong model (Qwen2.5-32B)")
        ax.plot(x, weak, color=ORANGE, linewidth=2, marker="s", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label="Weak model (Qwen2.5-3B)")
        # Direct labels at the right end, in text ink (series identity comes from the marker).
        ax.annotate(f"strong {strong[-1]:.0f}%", (x[-1], strong[-1]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=INK)
        ax.annotate(f"weak {weak[-1]:.0f}%", (x[-1], weak[-1]), xytext=(6, -10),
                    textcoords="offset points", fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xlim(0.5, 11.8)
        ax.set_title(TITLES[name], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Router score group (10% of prompts each)", color=INK_2, fontsize=9)
    axes[0].set_ylabel("Accuracy (%)", color=INK_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, loc="lower center", ncol=2)
    fig.suptitle(f"{router.upper()} router: model accuracy by router score (group 1 = lowest scores, "
                 f"10 = highest). A useful router shows the weak model doing worse as the score rises.",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    parser.add_argument("--smoke", action="store_true", help="Check the code on the --limit score file")
    args = parser.parse_args()

    rows = load(args.router, args.smoke)
    summary = summarize(rows)
    suffix = "_smoke" if args.smoke else ""
    metrics_path = ROOT / "results" / "metrics" / f"router_sanity_{args.router}{suffix}.json"
    write_json(metrics_path, {
        "router": args.router, "prompts": len(rows),
        "labels": {"weak_wrong": "weak model answered wrong",
                   "strong_helps": "weak model wrong and strong model right"},
        "by_dataset": summary,
    })
    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    hist_path = figures / f"router_{args.router}_score_hist{suffix}.png"
    decile_path = figures / f"router_{args.router}_accuracy_by_decile{suffix}.png"
    plot_histograms(rows, summary, args.router, hist_path)
    plot_deciles(summary, args.router, decile_path)

    print(f"{'':8}{'n':>6}{'median':>8}{'p10-p90':>15}{'AUC weak wrong':>22}{'AUC strong helps':>24}")
    for name in DATASETS:
        s = summary[name]
        print(f"{name:8}{s['n']:>6}{s['score']['p50']:>8.3f}{s['score']['p10']:>8.3f}-{s['score']['p90']:.3f}"
              f"{s['auc_weak_wrong']:>10.3f} ({s['auc_weak_wrong_ci95'][0]:.3f}-{s['auc_weak_wrong_ci95'][1]:.3f})"
              f"{s['auc_strong_helps']:>12.3f} ({s['auc_strong_helps_ci95'][0]:.3f}-{s['auc_strong_helps_ci95'][1]:.3f})")
    print("\nWeak / strong accuracy (%) by score decile, all prompts:")
    for d in summary["all"]["deciles"]:
        print(f"  {d['decile']:>2}  score {d['score_min']:.3f}-{d['score_max']:.3f}  "
              f"weak {100 * d['weak_accuracy']:5.1f}  strong {100 * d['strong_accuracy']:5.1f}")
    for path in (metrics_path, hist_path, decile_path):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
