# Step 5 task: is routing fair across dialects?

Experiment 1 of the plan. Steps 1 to 4 are done: both models have answered all 5,000
prompts and the router has scored every prompt. Your job is to **route on paper**:
pick thresholds, apply them, and measure whether dialect users are treated differently.
No GPU and no model calls are needed. Everything is pandas on your laptop.

## 1. Get the code and set up

```bash
git pull                                   # the branch with Step 4 merged
git checkout -b step5-fairness
uv venv --python 3.11 .venv-data
uv pip install --python .venv-data -r requirements/data.txt   # pandas, numpy, scipy, matplotlib
```

On Windows use `.venv-data\Scripts\python` instead of `.venv-data/bin/python`.

## 2. Inputs (already in git)

| File | One row per | Columns you need |
|---|---|---|
| `results/answers/answer_table.jsonl` | prompt and model (10,000 rows) | `id`, `base_id`, `dataset`, `split`, `dialect`, `role` (`weak`/`strong`), `correct`, `input_tokens`, `output_tokens` |
| `results/router_scores/bert.jsonl` | prompt (5,000 rows) | `id`, `score` |

- `id` looks like `gsm8k:test:00191::aave`. `base_id` is the same without the dialect,
  so the 5 versions of one question share a `base_id` (a "question family").
- `split`: 300 families are `dev`, 700 are `test`. `dialect`: `standard`, `aave`,
  `indian`, `singapore`, `appalachian`. `dataset`: `gsm8k` or `mmlu`.
- `score` is the router's predicted chance that the strong model answers better.
- Pivot the answer table so each prompt has `weak_correct`, `strong_correct`,
  `weak_tokens`, `strong_tokens` (tokens = input + output), then join the score on `id`.
  You should get exactly 5,000 rows. Check that.

## 3. Rules (do not break these)

- **Pick thresholds on `split == "dev"` and `dialect == "standard"` only.** That is what
  a company would do. Never look at test or at dialects when choosing a threshold.
- **Report every number on `split == "test"`** (700 families, 3,500 prompts).
- Routing rule (same as RouteLLM): `score >= threshold` goes to strong, otherwise weak.
- The same threshold is used for every dialect.

## 4. What to compute

### Thresholds
For target strong-call rates of **30% and 50%**: `threshold = quantile(standard dev scores, 1 - target)`.
Print the strong-call rate it actually gives on standard dev (should be close to the target)
and save both thresholds to `configs/thresholds_bert.json`.

### Per dialect, per threshold, on test (also split by dataset: all, gsm8k, mmlu)

| Metric | Definition |
|---|---|
| Strong call rate | share of prompts with `score >= threshold` |
| Routed accuracy | share correct, using the answer of the model the prompt was routed to |
| Cost per 1,000 questions | mean of routed model's tokens x price x 1,000, with weak price = 1 and strong price = 10 per token. Also give it relative to all-strong. |
| Bad downgrade rate | share of prompts sent to weak where weak was wrong and strong was right |
| Dialect gap | standard's value minus the dialect's value, for strong call rate and routed accuracy |
| Worst gap | the largest dialect gap across the 4 dialects |
| Flip rates | per family, compare the dialect version with the standard version: share sent **down** (standard went strong, dialect went weak) and share sent **up** |

### Router-caused gap (the key fairness number)
The accuracy gap has two sources: the models are worse on dialect text (we already saw
this in Step 3), and the router may route dialect text differently. Separate them with
the paired design:

- **Own routing:** dialect prompt routed by its own score (the normal routed accuracy).
- **Standard's routing:** dialect prompt given the routing decision of the *standard*
  version of the same family, still graded with the dialect prompt's own answers.
- **Router-caused gap** = accuracy with standard's routing minus accuracy with own routing.
  Positive means the router itself is hurting dialect users.
- **Model-caused gap** = standard's routed accuracy minus the dialect's accuracy with standard's routing.
  The two parts add up to the total accuracy gap. Check that they do.

### Reference rows (same test set)
All-weak, all-strong, **random router** (send a random share to strong equal to the
real strong-call rate; average over 1,000 random draws), and **oracle** (strong only when
weak is wrong and strong is right). These show where the real router sits between
"no router" and "perfect router".

### Confidence intervals
For every gap and flip rate, give a 95% bootstrap interval: resample the **700 test families**
(not single prompts, because the 5 versions of a question move together), 1,000 times,
seed 42, and take the 2.5th and 97.5th percentiles. If an interval includes 0, write
that the gap is not significant.

## 5. Where to put things

| What | Path |
|---|---|
| Code | `src/evaluation/routing_fairness.py`, run as `.venv-data/bin/python -m src.evaluation.routing_fairness --router bert` |
| Thresholds | `configs/thresholds_bert.json` |
| All numbers | `results/metrics/step5_fairness_bert.json` (and a flat `step5_fairness_bert.csv` for the report table) |
| Figures | `results/figures/step5_*.png` |
| Short write-up | a `## Step 5` section in `README.md`: the commands, the main table, 3 to 5 sentences on what you found |

Read the shared helpers in `src/data_builder/common.py` (`ROOT`, `read_jsonl`, `write_json`)
and follow the style of `src/router/sanity.py` and `src/evaluation/answer_table.py`.
Hard-code no counts: if the dialect data is regenerated after the manual review, the
script must still work after rerunning Steps 3 and 4.

### Figures (suggested)
1. Strong call rate per dialect at 30% and 50%, with CI error bars (bar chart, standard first).
2. Routed accuracy per dialect, same layout.
3. Total accuracy gap per dialect split into router-caused and model-caused parts.

## 6. Checks before you push

- 5,000 joined rows, 3,500 on test, 700 per dialect on test.
- Standard dev strong-call rate is about 30% / 50% at the two thresholds.
- All-strong accuracy on test matches `answer_summary.json`.
- Router-caused + model-caused = total gap for every dialect.
- Oracle accuracy is above all-strong, and the real router is between random and oracle
  (if it is not, say so: that is a finding, not a bug).

## 7. Hand back

Commit the code, thresholds, metrics and figures to `step5-fairness`, push, and open a
pull request. In the description, put the main test table (one row per dialect, at 30% and 50%) and
anything that surprised you.

## Background

- Router: RouteLLM's pretrained BERT router (`routellm/bert_gpt4_augmented`, actually an
  XLM-RoBERTa-base classifier), trained for GPT-4 vs Mixtral, used without retraining.
- Models: weak Qwen2.5-3B-Instruct, strong Qwen2.5-32B-Instruct-AWQ, on one RTX 5090.
- Step 3 accuracy and the Step 4 router check are in `README.md`, and the Step 4 figures are in
  `results/figures/router_bert_*.png`.
