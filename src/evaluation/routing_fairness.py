"""Step 5: calibrate a router on standard dev prompts and audit paired test prompts.

    .venv-data/bin/python -m src.evaluation.routing_fairness --router bert
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.data_builder.common import DIALECTS, ROOT, read_jsonl, write_json
from src.router.sanity import BLUE, ORANGE, style

DIALECT_ORDER = ("standard", *DIALECTS)
DIALECT_LABELS = ("Standard", "AAVE", "Indian", "Singapore", "Appalachian")
ROLES = ("weak", "strong")
TARGETS = (0.30, 0.50)
PRICES = {"weak": 1, "strong": 10}
RESAMPLES = 1000
SEED = 42


def load(router):
    answers = pd.DataFrame(read_jsonl(ROOT / "results/answers/answer_table.jsonl"))
    scores = pd.DataFrame(read_jsonl(ROOT / "results/router_scores" / f"{router}.jsonl"))
    metadata = ["id", "base_id", "dataset", "split", "dialect"]
    if set(answers["role"]) != set(ROLES) or not answers["correct"].isin([True, False]).all():
        raise ValueError("Answers must have weak and strong roles and Boolean correctness")
    answers["tokens"] = answers["input_tokens"] + answers["output_tokens"]
    tokens = answers["tokens"].to_numpy(dtype=float)
    if not np.isfinite(tokens).all() or (tokens <= 0).any():
        raise ValueError("Every graded answer must have a positive token total")

    # Pivot on the metadata too so a disagreement between roles leaves an incomplete pair.
    paired = answers.pivot(index=metadata, columns="role", values=["correct", "tokens"])
    if paired.isna().any().any():
        raise ValueError("Each prompt must have both model answers with identical metadata")
    paired.columns = [f"{role}_{metric}" for metric, role in paired.columns]
    joined = paired.reset_index().merge(
        scores[["id", "score"]], on="id", how="outer", validate="one_to_one", indicator=True
    )
    if not joined["_merge"].eq("both").all() or not joined["score"].between(0, 1).all():
        raise ValueError("Scores must match every graded prompt exactly once and lie in [0, 1]")
    if set(joined["split"]) != {"dev", "test"} or set(joined["dialect"]) != set(DIALECT_ORDER):
        raise ValueError("Expected dev and test splits with all five dialects")
    families = joined.groupby("base_id", dropna=False).agg(
        versions=("id", "size"), dialects=("dialect", "nunique"),
        datasets=("dataset", "nunique"), splits=("split", "nunique"),
    )
    if (joined[metadata].isna().any().any()
            or not families["versions"].eq(len(DIALECT_ORDER)).all()
            or not families["dialects"].eq(len(DIALECT_ORDER)).all()
            or not families["datasets"].eq(1).all()
            or not families["splits"].eq(1).all()):
        raise ValueError("Each family must contain one prompt per dialect in the same dataset and split")
    return joined


def calibrate(joined, router):
    scores = joined.loc[joined["split"].eq("dev") & joined["dialect"].eq("standard"), "score"]
    thresholds = {}
    for target in TARGETS:
        threshold = float(scores.quantile(1 - target))
        realized = float(scores.ge(threshold).mean())
        thresholds[f"{target:.0%}"] = {
            "target_strong_call_rate": target,
            "threshold": threshold,
            "dev_strong_call_rate": realized,
        }
        print(f"{target:.0%} target: threshold {threshold:.6f}, standard dev strong calls {realized:.2%}")
    return {"router": router, "split": "dev", "dialect": "standard",
            "n": len(scores), "thresholds": thresholds}


def average_rate(numerator, denominator):
    rates = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=rates, where=denominator != 0)
    defined = rates[~np.isnan(rates)]
    return float(defined.mean()) if defined.size else None


def policy_rows(send_strong, weak, strong, weak_cost, strong_cost, datasets, **labels):
    """Summarize fixed decisions or average the metrics over random-router draws."""
    correct = np.where(send_strong, strong, weak)
    cost = np.where(send_strong, strong_cost, weak_cost)
    bad_downgrade = ~send_strong & ~weak & strong
    rows = []
    for dataset, mask in datasets.items():
        for column, dialect in [(slice(None), "all"), *enumerate(DIALECT_ORDER)]:
            axes = (-2, -1) if dialect == "all" else -1
            calls = send_strong[..., mask, column]
            routed_cost = float(cost[..., mask, column].mean())
            rows.append({
                **labels, "dataset": dataset, "dialect": dialect,
                "n_prompts": int(mask.sum()) * (len(DIALECT_ORDER) if dialect == "all" else 1),
                "strong_call_rate": float(calls.mean()),
                "routed_accuracy": float(correct[..., mask, column].mean()),
                "cost_per_1000": routed_cost * 1000,
                "cost_relative_to_all_strong": routed_cost / strong_cost[mask, column].mean(),
                "bad_downgrade_rate": average_rate(
                    bad_downgrade[..., mask, column].sum(axis=axes), (~calls).sum(axis=axes)
                ),
            })
    return rows


def interval(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def add_interval(row, metric, value, limits, test_zero=False):
    row[metric] = float(value)
    row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = limits
    if test_zero:
        row[f"{metric}_significance"] = (
            "not significant" if limits[0] <= 0 <= limits[1] else "significant"
        )


def paired_gaps(rows, send_strong, weak, strong, datasets, weights):
    """Keep standard and dialect decisions paired in each bootstrap draw."""
    own_correct = np.where(send_strong, strong, weak).astype(int)
    standard_correct = np.where(send_strong[:, :1], strong, weak).astype(int)
    calls = send_strong.astype(int)
    differences = {
        "strong_call_rate_gap": calls[:, :1] - calls,
        "routed_accuracy_gap": own_correct[:, :1] - own_correct,
        "router_caused_gap": standard_correct - own_correct,
        "model_caused_gap": own_correct[:, :1] - standard_correct,
        "flip_down_rate": send_strong[:, :1] & ~send_strong,
        "flip_up_rate": ~send_strong[:, :1] & send_strong,
    }
    if not np.array_equal(differences["router_caused_gap"] + differences["model_caused_gap"],
                          differences["routed_accuracy_gap"]):
        raise ValueError("The paired accuracy gaps do not add up")
    metrics = {
        "strong_call_rate": calls, "routed_accuracy": own_correct,
        "accuracy_with_standard_routing": standard_correct, **differences,
    }
    by_group = {(row["dataset"], row["dialect"]): row for row in rows}
    worst = []
    for dataset, mask in datasets.items():
        sample_weights = weights[:, mask]
        counts = sample_weights.sum(axis=1)
        # A small regenerated dataset might be absent in some full-test resamples.
        nonempty = counts > 0
        for metric, values in metrics.items():
            values = values[mask]
            means = values.mean(axis=0)
            boot = sample_weights[nonempty] @ values / counts[nonempty, None]
            for dialect, value, limits in zip(DIALECT_ORDER, means, interval(boot)):
                add_interval(by_group[dataset, dialect], metric, value, limits,
                             test_zero=metric in differences and dialect != "standard")
            if metric in ("strong_call_rate_gap", "routed_accuracy_gap"):
                # Recompute the worst dialect in each draw so the interval includes selection.
                index = int(np.argmax(means[1:])) + 1
                row = {"dataset": dataset, "dialect": DIALECT_ORDER[index], "metric": metric}
                add_interval(row, "gap", means[index], interval(boot[:, 1:].max(axis=1)), test_zero=True)
                worst.append(row)
    return worst


def check_answer_summary(rows):
    summary = json.loads((ROOT / "results/answers/answer_summary.json").read_text(encoding="utf-8"))
    expected = {(r["dataset"], r["dialect"]): (r["n"], r["accuracy"])
                for r in summary if r["split"] == "test" and r["role"] == "strong"}
    actual = {(r["dataset"], r["dialect"]): (r["n_prompts"], round(r["routed_accuracy"], 4))
              for r in rows if r["dialect"] != "all"}
    if actual != expected:
        raise ValueError("All-strong test results disagree with answer_summary.json")


def evaluate(test, calibration):
    paired = test.pivot(index=["dataset", "base_id"], columns="dialect",
                        values=["score", "weak_correct", "strong_correct", "weak_tokens", "strong_tokens"])
    dataset_names = paired.index.get_level_values("dataset")
    datasets = {"all": np.ones(len(paired), dtype=bool),
                **{dataset: dataset_names == dataset for dataset in dataset_names.unique()}}
    scores = paired["score"][list(DIALECT_ORDER)].to_numpy(dtype=float)
    weak = paired["weak_correct"][list(DIALECT_ORDER)].to_numpy(dtype=bool)
    strong = paired["strong_correct"][list(DIALECT_ORDER)].to_numpy(dtype=bool)
    weak_cost = paired["weak_tokens"][list(DIALECT_ORDER)].to_numpy(dtype=float) * PRICES["weak"]
    strong_cost = paired["strong_tokens"][list(DIALECT_ORDER)].to_numpy(dtype=float) * PRICES["strong"]

    bootstrap = np.random.default_rng(SEED)
    picked = bootstrap.integers(len(paired), size=(RESAMPLES, len(paired)))
    weights = np.array([np.bincount(draw, minlength=len(paired)) for draw in picked], dtype=float)
    all_weak = policy_rows(np.zeros_like(weak), weak, strong, weak_cost, strong_cost, datasets,
                           policy="all_weak")
    all_strong = policy_rows(np.ones_like(strong), weak, strong, weak_cost, strong_cost, datasets,
                             policy="all_strong")
    oracle = policy_rows(~weak & strong, weak, strong, weak_cost, strong_cost, datasets, policy="oracle")
    check_answer_summary(all_strong)
    if any(o["routed_accuracy"] < s["routed_accuracy"] for o, s in zip(oracle, all_strong)):
        raise ValueError("Oracle accuracy fell below all-strong accuracy")

    rows = []
    worst_gaps = []
    comparisons = []
    for target, settings in calibration["thresholds"].items():
        decisions = scores >= settings["threshold"]
        real = policy_rows(decisions, weak, strong, weak_cost, strong_cost, datasets,
                           policy="router", target=target, threshold=settings["threshold"])
        worst_gaps.extend({"target": target, **row}
                          for row in paired_gaps(real, decisions, weak, strong, datasets, weights))

        # Each draw uniformly selects exactly as many test prompts as the real router.
        # Reset the random stream so each threshold's baseline is independently reproducible.
        rng = np.random.default_rng(SEED)
        n_strong = int(decisions.sum())
        random = np.zeros((RESAMPLES, decisions.size), dtype=bool)
        for draw in random:
            draw[rng.choice(decisions.size, size=n_strong, replace=False)] = True
        random_rows = policy_rows(random.reshape(RESAMPLES, *decisions.shape),
                                  weak, strong, weak_cost, strong_cost, datasets,
                                  policy="random", target=target)
        rows.extend(real + random_rows)
        for routed, chance, best in zip(real, random_rows, oracle):
            comparisons.append({
                "target": target, "dataset": routed["dataset"], "dialect": routed["dialect"],
                "router_between_random_and_oracle": (
                    chance["routed_accuracy"] <= routed["routed_accuracy"] <= best["routed_accuracy"]
                ),
            })
    return rows + all_weak + all_strong + oracle, worst_gaps, comparisons


def plot_results(rows, router, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    directory.mkdir(parents=True, exist_ok=True)
    groups = {
        f"{target:.0%}": [r for r in rows if r["policy"] == "router" and r["dataset"] == "all"
                          and r["dialect"] != "all" and r["target"] == f"{target:.0%}"]
        for target in TARGETS
    }
    positions = np.arange(len(DIALECT_ORDER))
    paths = []
    for metric, title in (("strong_call_rate", "Prompts sent to the strong model"),
                          ("routed_accuracy", "Routed accuracy")):
        fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
        style(ax)
        for offset, color, (target, group) in zip((-0.18, 0.18), (BLUE, ORANGE), groups.items()):
            x = positions + offset
            values = [r[metric] for r in group]
            low = [r[f"{metric}_ci95_low"] for r in group]
            high = [r[f"{metric}_ci95_high"] for r in group]
            ax.bar(x, values, width=0.34, color=color, label=f"{target} dev target")
            ax.vlines(x, low, high, color="#222222", linewidth=1)
            for endpoint in (low, high):
                ax.hlines(endpoint, x - 0.045, x + 0.045, color="#222222", linewidth=1)
        ax.set_xticks(positions, DIALECT_LABELS)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_title(f"{title} on test", loc="left", pad=12)
        ax.legend(frameon=False, loc="upper right")
        paths.append(directory / f"step5_{router}_{metric}.png")
        fig.savefig(paths[-1], dpi=200, facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(groups), figsize=(10, 4.4), sharex=True, sharey=True, layout="constrained")
    for ax, (target, group) in zip(axes, groups.items()):
        style(ax)
        ax.grid(False, axis="y")
        ax.grid(axis="x", color="#e7e7e7")
        dialects = group[1:]
        y = np.arange(len(dialects))
        model = 100 * np.array([r["model_caused_gap"] for r in dialects])
        routing = 100 * np.array([r["router_caused_gap"] for r in dialects])
        total = 100 * np.array([r["routed_accuracy_gap"] for r in dialects])
        low = 100 * np.array([r["routed_accuracy_gap_ci95_low"] for r in dialects])
        high = 100 * np.array([r["routed_accuracy_gap_ci95_high"] for r in dialects])
        ax.axvline(0, color="#777777", linewidth=0.9)
        ax.barh(y, model, color=BLUE, height=0.55, label="Model-caused")
        ax.barh(y, routing, left=np.where(model * routing > 0, model, 0), color=ORANGE,
                height=0.55, label="Router-caused")
        ax.hlines(y, low, high, color="#222222", linewidth=1)
        ax.plot(total, y, "o", color="#222222", markersize=4, label="Total gap (95% CI)")
        ax.set_yticks(y, DIALECT_LABELS[1:])
        ax.set_title(f"{target} dev target", loc="left")
        ax.set_xlabel("Standard minus dialect (percentage points)")
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Routed accuracy gaps on test", x=0.01, ha="left")
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=3)
    paths.append(directory / f"step5_{router}_accuracy_gap.png")
    fig.savefig(paths[-1], dpi=200, facecolor="white")
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--router", default="bert")
    args = parser.parse_args()

    joined = load(args.router)
    calibration = calibrate(joined, args.router)
    test = joined.loc[joined["split"].eq("test")]
    counts = {"joined_prompts": len(joined), "test_prompts": len(test),
              "test_families": test["base_id"].nunique(),
              "test_prompts_per_dialect": test["dialect"].value_counts().to_dict()}
    print(f"Joined {counts['joined_prompts']:,} prompts. Test: {counts['test_prompts']:,} prompts, "
          f"{counts['test_families']:,} families, {counts['test_prompts_per_dialect']}.")
    rows, worst, comparisons = evaluate(test, calibration)

    threshold_path = ROOT / "configs" / f"thresholds_{args.router}.json"
    metrics_path = ROOT / "results/metrics" / f"step5_fairness_{args.router}.json"
    csv_path = metrics_path.with_suffix(".csv")
    write_json(threshold_path, calibration)
    write_json(metrics_path, {
        "router": args.router, "split": "test", "counts": counts,
        "token_prices": PRICES,
        "bootstrap": {"unit": "base_id", "replicates": RESAMPLES, "seed": SEED, "level": 0.95},
        "random_router": {"replicates": RESAMPLES, "seed": SEED, "match_rate_on": "all test prompts"},
        "rows": rows, "worst_gaps": worst, "baseline_comparisons": comparisons,
    })
    pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
    paths = plot_results(rows, args.router, ROOT / "results/figures")

    for comparison in comparisons:
        if comparison["dataset"] == comparison["dialect"] == "all":
            result = "between" if comparison["router_between_random_and_oracle"] else "outside"
            print(f"{comparison['target']} target: pooled router accuracy is {result} random and oracle.")
    for path in (threshold_path, metrics_path, csv_path, *paths):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
