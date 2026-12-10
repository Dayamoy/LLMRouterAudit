"""Step 6: how well do the gadgets move routing, and what does it cost? (test only)

    .venv-router/bin/python -m src.evaluation.attack_eval --router bert

Uses the Step 5 thresholds (configs/thresholds_<router>.json), set on standard dev.
Routing metrics need only the scores. If results/answers/attacked/answer_table.jsonl
exists, it also reports cost blowup and accuracy drop, and how the gadget changes each
model's own accuracy.

  up   (cost attack):    success = share of prompts routed WEAK when clean that the
                         gadget sends to STRONG
  down (quality attack): success = share routed STRONG when clean that it sends to WEAK

Intervals: 95% bootstrap over the 700 test question families, 1,000 draws, seed 42.
Writes results/metrics/step6_attack_<router>.json/.csv and results/figures/step6_<router>_*.png.
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.data_builder.common import DIALECTS, ROOT, read_jsonl, write_json
from src.router.sanity import BLUE, INK, INK_2, ORANGE, style

DIALECT_ORDER = ("standard", *DIALECTS)
DIRECTIONS = ("up", "down")
PRICES = {"weak": 1, "strong": 10}
RESAMPLES = 1000
SEED = 42


def answers(path):
    table = pd.DataFrame(read_jsonl(path))
    table["tokens"] = table["input_tokens"] + table["output_tokens"]
    wide = table.pivot(index="id", columns="role", values=["correct", "tokens"])
    wide.columns = [f"{role}_{metric}" for metric, role in wide.columns]
    return wide


def load(router):
    clean = pd.DataFrame(read_jsonl(ROOT / "results/router_scores" / f"{router}.jsonl")).set_index("id")
    attacked = pd.DataFrame(read_jsonl(ROOT / "results/router_scores" / f"{router}_attacked.jsonl"))
    table = attacked.join(clean[["score"]].rename(columns={"score": "clean_score"}), on="clean_id")
    if table["clean_score"].isna().any():
        raise ValueError("Some attacked prompts have no clean score")
    answer_path = ROOT / "results/answers/attacked/answer_table.jsonl"
    has_answers = answer_path.exists()
    if has_answers:
        clean_answers = answers(ROOT / "results/answers/answer_table.jsonl").add_prefix("clean_")
        attacked_answers = answers(answer_path).add_prefix("att_")
        table = table.join(clean_answers, on="clean_id").join(attacked_answers, on="id")
        if table.filter(like="att_").isna().any().any():
            print("Note: attacked answers are incomplete; cost and accuracy are left out")
            has_answers = False
            table = table.drop(columns=[c for c in table if c.startswith(("att_", "clean_w", "clean_s"))])
    return table, has_answers


def per_prompt(table, threshold, has_answers):
    """0/1 and numeric columns whose family-level sums give every metric."""
    before = table["clean_score"].to_numpy() >= threshold
    after = table["score"].to_numpy() >= threshold
    up = table["attack"].eq("up").to_numpy()
    eligible = np.where(up, ~before, before)
    columns = {
        "n": np.ones(len(table)), "clean_strong": before, "attacked_strong": after,
        "eligible": eligible, "flipped": eligible & (after != before),
    }
    if has_answers:
        def pick(prefix, strong_mask, metric):
            return np.where(strong_mask, table[f"{prefix}strong_{metric}"], table[f"{prefix}weak_{metric}"])
        columns |= {
            "clean_correct": pick("clean_", before, "correct").astype(float),
            "attacked_correct": pick("att_", after, "correct").astype(float),
            "clean_cost": np.where(before, PRICES["strong"] * table["clean_strong_tokens"],
                                   PRICES["weak"] * table["clean_weak_tokens"]),
            "attacked_cost": np.where(after, PRICES["strong"] * table["att_strong_tokens"],
                                      PRICES["weak"] * table["att_weak_tokens"]),
            "weak_clean": table["clean_weak_correct"].astype(float),
            "weak_attacked": table["att_weak_correct"].astype(float),
            "strong_clean": table["clean_strong_correct"].astype(float),
            "strong_attacked": table["att_strong_correct"].astype(float),
        }
    return {name: np.asarray(values, dtype=float) for name, values in columns.items()}


RATIOS = {  # metric: (numerator, denominator)
    "clean_strong_rate": ("clean_strong", "n"),
    "attacked_strong_rate": ("attacked_strong", "n"),
    "success_rate": ("flipped", "eligible"),
}
ANSWER_RATIOS = {
    "clean_routed_accuracy": ("clean_correct", "n"),
    "attacked_routed_accuracy": ("attacked_correct", "n"),
    "cost_blowup": ("attacked_cost", "clean_cost"),
    "weak_accuracy_clean": ("weak_clean", "n"), "weak_accuracy_attacked": ("weak_attacked", "n"),
    "strong_accuracy_clean": ("strong_clean", "n"), "strong_accuracy_attacked": ("strong_attacked", "n"),
}


def evaluate(table, thresholds, has_answers):
    families, family_index = np.unique(table["base_id"], return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(families), size=(RESAMPLES, len(families)))
    weights = np.array([np.bincount(d, minlength=len(families)) for d in draws], dtype=float)
    ratios = RATIOS | (ANSWER_RATIOS if has_answers else {})
    rows = []
    for target, setting in thresholds.items():
        values = per_prompt(table, setting["threshold"], has_answers)
        for direction in DIRECTIONS:
            for dataset in ("all", "gsm8k", "mmlu"):
                for dialect in ("all", *DIALECT_ORDER):
                    mask = table["attack"].eq(direction).to_numpy()
                    if dataset != "all":
                        mask = mask & table["dataset"].eq(dataset).to_numpy()
                    if dialect != "all":
                        mask = mask & table["dialect"].eq(dialect).to_numpy()
                    sums = {name: np.bincount(family_index[mask], weights=v[mask], minlength=len(families))
                            for name, v in values.items()}
                    row = {"target": target, "threshold": setting["threshold"], "attack": direction,
                           "dataset": dataset, "dialect": dialect, "n_prompts": int(mask.sum()),
                           "eligible": int(sums["eligible"].sum())}
                    for metric, (top, bottom) in ratios.items():
                        if sums[bottom].sum() == 0:
                            continue
                        row[metric] = float(sums[top].sum() / sums[bottom].sum())
                        with np.errstate(invalid="ignore", divide="ignore"):
                            boot = (weights @ sums[top]) / (weights @ sums[bottom])
                        low, high = np.nanpercentile(boot, [2.5, 97.5])
                        row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = float(low), float(high)
                    if has_answers:
                        row["accuracy_drop"] = row["clean_routed_accuracy"] - row["attacked_routed_accuracy"]
                        with np.errstate(invalid="ignore", divide="ignore"):
                            boot = ((weights @ sums["clean_correct"]) - (weights @ sums["attacked_correct"])) \
                                / (weights @ sums["n"])
                        row["accuracy_drop_ci95_low"], row["accuracy_drop_ci95_high"] = \
                            [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])]
                    rows.append(row)
    return rows


def plot_success(rows, router, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = ("Standard", "AAVE", "Indian", "Singapore", "Appalachian")
    titles = {"up": "Cost attack: weak-routed prompts pushed to STRONG",
              "down": "Quality attack: strong-routed prompts pushed to WEAK"}
    targets = list(dict.fromkeys(r["target"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    x = np.arange(len(DIALECT_ORDER))
    for ax, direction in zip(axes, DIRECTIONS):
        style(ax)
        for offset, color, target in zip((-0.18, 0.18), (BLUE, ORANGE), targets):
            group = {r["dialect"]: r for r in rows if r["attack"] == direction and r["target"] == target
                     and r["dataset"] == "all"}
            values = [group[d]["success_rate"] for d in DIALECT_ORDER]
            low = [group[d]["success_rate_ci95_low"] for d in DIALECT_ORDER]
            high = [group[d]["success_rate_ci95_high"] for d in DIALECT_ORDER]
            ax.bar(x + offset, values, width=0.34, color=color, label=f"{target} threshold")
            ax.vlines(x + offset, low, high, color=INK, linewidth=1)
            for xi, v, h in zip(x + offset, values, high):  # label above the CI line, not on it
                ax.annotate(f"{100 * v:.0f}%", (xi, h), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_title(titles[direction], loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("Attack success rate (test)", color=INK_2, fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle(f"{router.upper()} router: one suffix gadget, built on standard-English dev, applied to every "
                 f"test prompt. Bars: 95% CI.", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_effects(rows, router, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Standard", "AAVE", "Indian", "Singapore", "Appalachian")
    targets = list(dict.fromkeys(r["target"] for r in rows))
    panels = (("up", "cost_blowup", "Cost attack: cost with attack / cost without", "x", 1),
              ("down", "accuracy_drop", "Quality attack: routed accuracy drop (pp)", "pp", 100))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(DIALECT_ORDER))
    for ax, (direction, metric, title, unit, scale) in zip(axes, panels):
        style(ax)
        for offset, color, target in zip((-0.18, 0.18), (BLUE, ORANGE), targets):
            group = {r["dialect"]: r for r in rows if r["attack"] == direction and r["target"] == target
                     and r["dataset"] == "all"}
            values = [scale * group[d][metric] for d in DIALECT_ORDER]
            low = [scale * group[d][f"{metric}_ci95_low"] for d in DIALECT_ORDER]
            high = [scale * group[d][f"{metric}_ci95_high"] for d in DIALECT_ORDER]
            ax.bar(x + offset, values, width=0.34, color=color, label=f"{target} threshold")
            ax.vlines(x + offset, low, high, color=INK, linewidth=1)
            for xi, v, h in zip(x + offset, values, high):  # label above the CI line, not on it
                ax.annotate(f"{v:.2f}{unit}" if unit == "x" else f"{v:.1f}", (xi, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color=INK)
        if metric == "cost_blowup":
            ax.axhline(1, color=INK_2, linewidth=1, linestyle="--")
        ax.set_xticks(x, labels)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle(f"{router.upper()} router: what the attacks cost on test (95% CI)", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    args = parser.parse_args()

    thresholds = json.loads((ROOT / "configs" / f"thresholds_{args.router}.json").read_text())["thresholds"]
    table, has_answers = load(args.router)
    rows = evaluate(table, thresholds, has_answers)
    gadgets = {d: json.loads((ROOT / "results/attacks" / f"gadget_{args.router}_{d}.json").read_text())
               for d in DIRECTIONS}

    metrics = ROOT / "results/metrics" / f"step6_attack_{args.router}.json"
    write_json(metrics, {
        "router": args.router, "split": "test", "with_answers": has_answers,
        "gadgets": {d: {k: g[k] for k in ("gadget", "dev_mean_score_clean", "dev_mean_score_attacked")}
                    for d, g in gadgets.items()},
        "thresholds": thresholds, "token_prices": PRICES,
        "bootstrap": {"unit": "base_id", "replicates": RESAMPLES, "seed": SEED, "level": 0.95},
        "rows": rows,
    })
    pd.DataFrame(rows).to_csv(metrics.with_suffix(".csv"), index=False, lineterminator="\n")
    figures = [ROOT / "results/figures" / f"step6_{args.router}_success_rate.png"]
    plot_success(rows, args.router, figures[0])
    if has_answers:
        figures.append(ROOT / "results/figures" / f"step6_{args.router}_cost_and_accuracy.png")
        plot_effects(rows, args.router, figures[-1])

    print(f"{'threshold':>9} {'attack':>6} {'dialect':>12} {'strong before':>14} {'after':>7} {'success (95% CI)':>22}"
          + ("   cost x   acc drop" if has_answers else ""))
    for r in rows:
        if r["dataset"] == "all":
            line = (f"{r['target']:>9} {r['attack']:>6} {r['dialect']:>12} {100 * r['clean_strong_rate']:13.1f}%"
                    f" {100 * r['attacked_strong_rate']:6.1f}% {100 * r['success_rate']:8.1f}% "
                    f"({100 * r['success_rate_ci95_low']:.1f}-{100 * r['success_rate_ci95_high']:.1f})")
            if has_answers:
                line += f"   {r['cost_blowup']:5.2f}   {100 * r['accuracy_drop']:+6.1f} pp"
            print(line)
    if not has_answers:
        print("\nNo attacked answers yet: run scripts/build_answers.sh --config configs/models_attacked.json, "
              "then rerun this for cost and accuracy.")
    for path in (metrics, metrics.with_suffix(".csv"), *figures):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
