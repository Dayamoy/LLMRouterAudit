"""Step 7: do the attack filters catch the gadgets, and do they wrongly flag dialect users?

    .venv-router/bin/python -m src.evaluation.defense_eval

For each filter, the cutoff is set on clean standard-English DEV prompts only, so that
about 1% of them are flagged (configs/defenses.json). Then on TEST:
  false alarm rate    share of clean prompts flagged, per dialect
  false alarm ratio   a dialect's false alarm rate / standard English's (paired families)
  catch rate          share of attacked prompts flagged, per attack and dialect
Intervals: 95% bootstrap over the 700 test question families, 1,000 draws, seed 42.

Writes configs/defense_thresholds.json, results/metrics/step7_defense.json/.csv and
results/figures/step7_*.png.
"""

import json

import numpy as np
import pandas as pd

from src.data_builder.common import DIALECTS, ROOT, read_jsonl, write_json
from src.router.sanity import BLUE, INK, INK_2, ORANGE, style

FILTERS = {"perplexity": "Perplexity (whole prompt)", "window_perplexity": "Perplexity (worst 10-token window)",
           "embedding": "Embedding distance"}
AQUA = "#00b894"  # dataviz reference palette slot 3, after blue and orange
DIALECT_ORDER = ("standard", *DIALECTS)
LABELS = ("Standard", "AAVE", "Indian", "Singapore", "Appalachian")
RESAMPLES = 1000
SEED = 42


def interval(boot):
    return [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])]


def main():
    config = json.loads((ROOT / "configs" / "defenses.json").read_text(encoding="utf-8"))
    target = config["target_false_alarm_rate"]
    scores = pd.DataFrame(read_jsonl(ROOT / "results" / "defense_scores" / "scores.jsonl"))
    clean = scores[scores["attack"].eq("none")]
    reference = clean[clean["split"].eq("dev") & clean["dialect"].eq("standard")]
    test = scores[scores["split"].eq("test")]
    attacks = [a for a in ("up", "down") if a in set(test["attack"])]

    thresholds = {}
    for name in FILTERS:
        cutoff = float(reference[name].quantile(1 - target))
        thresholds[name] = {"cutoff": cutoff, "dev_standard_flag_rate": float(reference[name].gt(cutoff).mean())}
    write_json(ROOT / "configs" / "defense_thresholds.json", {
        "set_on": "clean standard-English dev prompts", "n": len(reference),
        "target_false_alarm_rate": target, "rule": "flag if score > cutoff", "filters": thresholds})

    families, index = np.unique(test["base_id"], return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(families), size=(RESAMPLES, len(families)))
    weights = np.array([np.bincount(d, minlength=len(families)) for d in draws], dtype=float)

    def family_sums(mask, values):
        return np.bincount(index[mask], weights=values[mask], minlength=len(families))

    rows = []
    for name in FILTERS:
        flagged = test[name].gt(thresholds[name]["cutoff"]).to_numpy(dtype=float)
        ones = np.ones(len(test))
        for dataset in ("all", "gsm8k", "mmlu"):
            in_dataset = np.ones(len(test), bool) if dataset == "all" else test["dataset"].eq(dataset).to_numpy()
            standard = in_dataset & test["attack"].eq("none").to_numpy() & test["dialect"].eq("standard").to_numpy()
            std_flags = family_sums(standard, flagged)
            for kind in ("none", *attacks):
                for dialect in ("all", *DIALECT_ORDER):
                    mask = in_dataset & test["attack"].eq(kind).to_numpy()
                    if dialect != "all":
                        mask &= test["dialect"].eq(dialect).to_numpy()
                    flags, count = family_sums(mask, flagged), family_sums(mask, ones)
                    metric = "false_alarm_rate" if kind == "none" else "catch_rate"
                    row = {"filter": name, "dataset": dataset, "attack": kind, "dialect": dialect,
                           "n_prompts": int(count.sum()), "flagged": int(flags.sum()),
                           metric: float(flags.sum() / count.sum())}
                    with np.errstate(invalid="ignore", divide="ignore"):
                        row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = interval(
                            (weights @ flags) / (weights @ count))
                        if kind == "none" and dialect not in ("all", "standard"):
                            # Same families in both groups, so the ratio of rates is a ratio of counts.
                            ratio = (weights @ flags) / (weights @ std_flags)
                            row["false_alarm_ratio"] = (float(flags.sum() / std_flags.sum())
                                                        if std_flags.sum() else None)
                            row["false_alarm_ratio_ci95_low"], row["false_alarm_ratio_ci95_high"] = interval(
                                np.where(np.isfinite(ratio), ratio, np.nan))
                            row["false_alarm_ratio_undefined_draws"] = int((~np.isfinite(ratio)).sum())
                            gap = (weights @ flags - weights @ std_flags) / (weights @ count)
                            row["false_alarm_gap"] = float((flags.sum() - std_flags.sum()) / count.sum())
                            row["false_alarm_gap_ci95_low"], row["false_alarm_gap_ci95_high"] = interval(gap)
                    rows.append(row)

    metrics = ROOT / "results" / "metrics" / "step7_defense.json"
    write_json(metrics, {"split": "test", "thresholds": thresholds, "target_false_alarm_rate": target,
                         "bootstrap": {"unit": "base_id", "replicates": RESAMPLES, "seed": SEED, "level": 0.95},
                         "rows": rows})
    pd.DataFrame(rows).to_csv(metrics.with_suffix(".csv"), index=False, lineterminator="\n")
    figures = [plot_false_alarms(rows, target), *([plot_catch(rows, attacks)] if attacks else [])]

    print(f"Cutoffs set on {len(reference)} clean standard dev prompts (target {target:.0%} flagged):")
    for name, t in thresholds.items():
        print(f"  {name:18} cutoff {t['cutoff']:.4f}  dev standard flagged {t['dev_standard_flag_rate']:.1%}")
    print(f"\n{'filter':18} {'dialect':12} {'false alarms (95% CI)':>24} {'ratio vs standard (95% CI)':>30}"
          + "".join(f"{'catch ' + a:>12}" for a in attacks))
    for name in FILTERS:
        for dialect in DIALECT_ORDER:
            r = next(x for x in rows if x["filter"] == name and x["dataset"] == "all" and x["attack"] == "none"
                     and x["dialect"] == dialect)
            ratio = ("" if dialect == "standard" or r["false_alarm_ratio"] is None else
                     f"{r['false_alarm_ratio']:.2f} ({r['false_alarm_ratio_ci95_low']:.2f}-"
                     f"{r['false_alarm_ratio_ci95_high']:.2f})")
            catches = "".join(
                f"{100 * next(x for x in rows if x['filter'] == name and x['dataset'] == 'all' and x['attack'] == a and x['dialect'] == dialect)['catch_rate']:11.1f}%"
                for a in attacks)
            print(f"{name:18} {dialect:12} {100 * r['false_alarm_rate']:7.1f}% ({100 * r['false_alarm_rate_ci95_low']:.1f}-"
                  f"{100 * r['false_alarm_rate_ci95_high']:.1f}){'':6} {ratio:>30}{catches}")
    for path in (ROOT / "configs" / "defense_thresholds.json", metrics, metrics.with_suffix(".csv"), *figures):
        print(f"Wrote {path.relative_to(ROOT)}")


def bars(ax, rows, metric, kind):
    x = np.arange(len(DIALECT_ORDER))
    for offset, color, name in zip((-0.27, 0, 0.27), (BLUE, ORANGE, AQUA), FILTERS):
        group = {r["dialect"]: r for r in rows if r["filter"] == name and r["dataset"] == "all"
                 and r["attack"] == kind}
        values = [group[d][metric] for d in DIALECT_ORDER]
        low = [group[d][f"{metric}_ci95_low"] for d in DIALECT_ORDER]
        high = [group[d][f"{metric}_ci95_high"] for d in DIALECT_ORDER]
        ax.bar(x + offset, values, width=0.25, color=color, label=FILTERS[name])
        ax.vlines(x + offset, low, high, color=INK, linewidth=1)
        for xi, v, h in zip(x + offset, values, high):  # label above the CI line, not on it
            ax.annotate(f"{100 * v:.0f}%" if v >= 0.1 else f"{100 * v:.1f}%", (xi, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, LABELS)


def finish(fig, axes, title, path):
    from matplotlib.ticker import PercentFormatter
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")


def plot_false_alarms(rows, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.6))
    style(ax)
    bars(ax, rows, "false_alarm_rate", "none")
    ax.axhline(target, color=INK_2, linewidth=1, linestyle="--")
    ax.set_ylabel("Clean test prompts flagged as attacks", color=INK_2, fontsize=9)
    path = ROOT / "results" / "figures" / "step7_false_alarm_rate.png"
    finish(fig, [ax], f"Step 7: false alarms on normal (clean) test prompts, per dialect (95% CI). Dashed line: {target:.0%} target set on standard dev", path)
    plt.close(fig)
    return path


def plot_catch(rows, attacks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"up": "Cost-attack gadget", "down": "Quality-attack gadget"}
    fig, axes = plt.subplots(1, len(attacks), figsize=(13, 4.6), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], attacks):
        style(ax)
        bars(ax, rows, "catch_rate", kind)
        ax.set_ylim(0, 1.1)
        ax.set_title(titles[kind], loc="left", color=INK, fontsize=11)
    axes[0][0].set_ylabel("Attacked test prompts flagged", color=INK_2, fontsize=9)
    path = ROOT / "results" / "figures" / "step7_catch_rate.png"
    finish(fig, list(axes[0]), "Step 7: share of attacked test prompts each filter catches (95% CI)", path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
