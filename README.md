# LLMRouterAudit: Auditing the Security and Dialect Fairness of LLM Routers

Testing an LLM router for **security** and **fairness**.

A router sends easy questions to a cheap model and hard ones to an expensive
model. We ask whether it can be trusted:

1. **Security:** can an added text suffix change where a question goes?
2. **Fairness:** are dialect versions of the same question routed differently?
3. **Interaction:** do filters that block attacks wrongly flag dialect users more often?
4. **Fixes:** do "rewrite first" or "cheap model first" reduce these problems?

**Request flow:** question -> defense filter -> router -> weak or strong model -> log

## Structure

| Folder | Purpose |
|---|---|
| `data/raw/` | Downloaded GSM8K and MMLU (not committed) |
| `data/processed/` | Sampled questions, 300 dev / 700 test |
| `data/dialects/` | Multi-VALUE rewrites |
| `data/attacked/` | Questions with attack suffixes |
| `src/data_builder/` | Download, sample, split, and rewrite questions |
| `src/models/` | Run the weak (Qwen2.5-3B) and strong (Qwen2.5-32B) models |
| `src/router/` | RouteLLM scores and thresholds |
| `src/attacks/` | Suffix search |
| `src/defenses/` | Perplexity and embedding filters |
| `src/fixes/` | Rewrite first, cheap model first |
| `src/gateway/` | Live API and request logs |
| `src/evaluation/` | Grading, answer table, metrics, bootstrap intervals, charts |
| `configs/` | Model names, thresholds, seeds |
| `scripts/` | GPU cluster jobs |
| `results/` | Answers, router scores, metrics, figures |
| `tests/` | Tests |

## Setup

Each environment has its own file in [requirements/](requirements/), because vLLM,
RouteLLM, and Multi-VALUE need conflicting versions. Run all commands from the repo root.

| File | Python | Used for | Where |
|---|---|---|---|
| `data-build.txt` | 3.11 | Steps 1 and 2 only, including tests | Mac, Windows, Linux |
| `data.txt` | 3.11 | Data, grading, filters, metrics, charts | Mac, Windows, Linux |
| `dialect.txt` | 3.10 | Multi-VALUE rewrites | Mac, Windows, Linux |
| `router.txt` | 3.11 | RouteLLM scores (Step 4) | Mac, Windows, Linux |
| `gpu.txt` | 3.11 | Model answers (Step 3), serving and gateway | Linux GPU server only |

### 0. Before anything

1. Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
   - Mac: `brew install uv`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, then reopen the terminal.
2. The models are not gated, so no Hugging Face account or token is needed:
   - Weak: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
   - Strong: [Qwen2.5-32B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-AWQ) (4-bit)

   The plan's Llama 3.3 70B does not fit on one 32 GB RTX 5090, so we use a
   32B model from the same family as the weak model.

uv downloads the right Python version by itself, so no separate Python install is needed.

To run Python in an environment, use `.venv-NAME/bin/python` on Mac and Linux and
`.venv-NAME\Scripts\python` on Windows. The examples below use the Mac form.

### 1. Data and analysis

```bash
uv venv --python 3.11 .venv-data
uv pip install --python .venv-data -r requirements/data.txt
```

### 2. Dialect rewrites

```bash
uv venv --python 3.10 .venv-dialect
uv pip install --python .venv-dialect -r requirements/dialect.txt
```

Classes: `AfricanAmericanVernacular`, `IndianDialect`,
`ColloquialSingaporeDialect`, `AppalachianDialect`.

### 3. Router (Step 4)

```bash
uv venv --python 3.11 .venv-router
uv pip install --python .venv-router -r requirements/router.txt
```

### 4. Models (GPU server, Linux)

```bash
uv venv --python 3.11 .venv-gpu
uv pip install --python .venv-gpu -r requirements/gpu.txt
```

## Rules

- Tune on dev only. Use test only for final numbers.
- Set filter cutoffs on standard English dev questions only.
- Never commit API keys or tokens.
- Work on a branch and open a pull request.

## Steps 1 and 2: build the data

Packages run in the two virtual environments. Downloaded datasets live in
`data/raw/`, generated JSONL lives in `data/`, and language-model caches live in
`.cache/`. Recreating a virtual environment will not delete your datasets.

From the repository root in **Windows PowerShell**:

```powershell
# Install dependencies, download language resources, then run both steps.
powershell -ExecutionPolicy Bypass -File scripts/build_data.ps1 -Install

# Or run individual steps with the existing environments:
.\.venv-data\Scripts\python.exe -m src.data_builder.build_questions
.\.venv-dialect\Scripts\python.exe -m src.data_builder.prepare_dialects
.\.venv-dialect\Scripts\python.exe -m src.data_builder.build_dialects
.\.venv-data\Scripts\python.exe -m src.data_builder.validate --dialect-dir data/dialects
```

The `ExecutionPolicy` setting above applies only to that PowerShell process.
The direct Python commands work without enabling PowerShell scripts.
Use `-Step questions` or `-Step dialects` with the script to run only that step.
On Mac/Linux, use the same Python module commands with `.venv-data/bin/python`
and `.venv-dialect/bin/python`. Install the requirements first as shown above.

### MacBook: fresh clone and test

These commands are for Terminal on macOS. The project uses separate Python
3.11 and 3.10 environments; no activation is needed when using the explicit
Python paths below. Steps 1 and 2 run on CPU and do not need the models.

1. Check Git, then install uv using its
   [official installer](https://docs.astral.sh/uv/getting-started/installation/).
   If `git --version` prompts you to install Apple's command-line tools, finish
   that installation first.

   ```bash
   git --version
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Open a new Terminal tab after installation and check `uv --version`.
   If you already use Homebrew, `brew install uv` is an alternative.

2. Clone the review branch after it has been pushed:

   ```bash
   git clone --branch data-dialect-build https://github.com/Dayamoy/LLMRouterAudit.git
   cd LLMRouterAudit
   ```

   After this work is merged, use `--branch main` instead. If the repository
   is private, your teammate needs GitHub access to it.

3. Create fresh Mac environments and install the dependencies:

   ```bash
   uv venv --python 3.11 .venv-data
   uv pip install --python .venv-data/bin/python -r requirements/data-build.txt
   uv venv --python 3.10 .venv-dialect
   uv pip install --python .venv-dialect/bin/python -r requirements/dialect.txt
   ```

   uv downloads the required Python versions if needed. Do not copy Windows
   virtual environments onto the Mac. The smaller `data-build.txt` is sufficient
   for this stage; `data.txt` adds packages for later analysis.

4. Run the fast tests before starting model downloads:

   ```bash
   .venv-data/bin/python -m unittest discover -s tests -v
   ```

   Expected: all tests pass and the last line is `OK`.

5. Download/sample the data and prepare the dialect models:

   ```bash
   .venv-data/bin/python -m src.data_builder.build_questions
   .venv-data/bin/python -m src.data_builder.validate
   .venv-dialect/bin/python -m src.data_builder.prepare_dialects
   ```

   Expect 1,000 initial questions, followed by a sample dialect rewrite and
   `Dialect resources are ready.` The first setup downloads NLP models and
   needs several GB of free disk space and internet access.

6. Generate the dialects and fill the exact final quotas:

   ```bash
   .venv-dialect/bin/python -m src.data_builder.build_dialects
   .venv-data/bin/python -m src.data_builder.validate --dialect-dir data/dialects
   ```

   Expected final result: **500 GSM8K + 500 MMLU = 1,000 unique questions**,
   split into 300 dev and 700 test. Counting standard English plus the four
   dialect versions gives 5,000 prompts. Generation can take a while on CPU;
   rerun the same command to resume an interrupted job.

7. Complete the human review described below, then run:

   ```bash
   .venv-data/bin/python -m src.data_builder.apply_review && \
     .venv-data/bin/python -m src.data_builder.validate --dialect-dir data/dialects/reviewed
   ```

   If selected questions are rejected, rerun the dialect builder, review the
   added replacement entries, and repeat this command. Pending reviews never
   get silently accepted, and a smaller reviewed set is not published.

For a one-command setup and automatic build, after cloning and installing uv:

```bash
bash scripts/build_data.sh --install
```

For later runs use `bash scripts/build_data.sh`. To run just Step 1 use
`bash scripts/build_data.sh --step questions`. `--step dialects` checks the
input/replacement pool and runs Step 2. The human review remains a separate step.

### Sharing the code for review

Push the `data-dialect-build` branch and open a pull request to `main`. Have the
teammate run the Mac steps and review the changes before merging. Commit the
source, tests, scripts, requirements, config and README. Generated question
files, checkpoints, raw downloads, models, virtual environments and caches are
ignored by Git, so a fresh clone builds its own outputs without Windows-specific
environment metadata. Do not force-add those generated directories.

The Windows run and automated tests are checked locally. The Mac launcher is
syntax-checked, and dependencies have been resolved for both Apple Silicon and
Intel Macs. Actual macOS execution still needs the teammate's confirmation.

**Step 1** downloads the original test split from
[GSM8K](https://huggingface.co/datasets/openai/gsm8k) and
[MMLU](https://huggingface.co/datasets/cais/mmlu). The dataset revisions and seed
are fixed in [configs/data.json](configs/data.json). It samples 500 questions
from each dataset, including 8 or 9 questions from each of MMLU's 57 subjects.
Dev contains 150 questions from each dataset; test contains 350 from each.
These are our project splits, both sampled from the upstream test sets.
Step 1 also prepares unused source questions in `data/raw/reserve_questions.jsonl`,
with fixed dev/test assignments, for replacing questions that fail Step 2.

| Output | Contents |
|---|---|
| `data/processed/dev.jsonl` | Initial 300-question dev sample, before rewrite checks |
| `data/processed/test.jsonl` | Initial 700-question test sample, before rewrite checks |
| `data/processed/manifest.json` | Source revisions, checksums, seed, counts |
| `data/dialects/candidates_<dialect>.jsonl` | All attempted rewrites; resumable checkpoints |
| `data/dialects/questions/dev.jsonl`, `test.jsonl` | Final 1,000 unique questions: 500 GSM8K + 500 MMLU, split 300/700 |
| `data/dialects/dev.jsonl`, `test.jsonl` | Five versions per final question: 1,500 dev + 3,500 test prompts |
| `data/dialects/selection.json` | Original-to-replacement IDs and selection checksums |
| `data/dialects/rejected.jsonl` | Failed number checks or per-question transformation errors |
| `data/dialects/report.json` | Actual retained counts, unchanged rewrites, exclusions |
| `data/dialects/review.jsonl` | Up to 15 random dev rewrites per reviewer, two reviewers by default |

Each base row has `id`, `dataset`, `split`, `question`, `answer`, and `prompt`.
GSM8K's `answer` is the final numeric string after `####`; `solution` retains the
original worked solution. MMLU adds `subject` and `choices`; its `answer` is A–D.
`question` contains only the stem, while `prompt` includes the labeled options.
Use `prompt` as model input. Never send the gold answer or solution to a model.

**Step 2** uses [Multi-VALUE](https://github.com/SALT-NLP/multi-value) for the
four dialects listed above. Only question stems are rewritten; options and
answers remain unchanged. Each variant has a unique `id`, a shared `base_id`,
the original split, a `dialect`, and a per-question rewrite seed.
Numeric checks compare signed numbers, decimals, fractions, percentages,
repeated values, and common number words. They also reject newly added numbers.
An added word `one` is instead flagged for manual review: Multi-VALUE also
uses it grammatically, especially in Singapore English, so automatically treating
every added `one` as a new quantity would disproportionately exclude that dialect.
These checks can reject harmless edits and cannot prove that a rewrite preserves
meaning. Review flags remain attached to each candidate and review entry.

The final checked set must contain **exactly 500 GSM8K and 500 MMLU questions**.
This is 1,000 unique questions, with 5,000 prompts when their five versions are
counted separately. If any variant fails automatic checks, the entire family
is replaced with an unused question from the same dataset and split (and the
same MMLU subject). All four new rewrites must pass before that replacement is
selected. No question moves between dev and test, and no failed rewrite or
duplicate is used to fill the target count. If a reserve pool is exhausted,
the command fails rather than publishing a smaller final set.

Use `data/dialects/questions/` for the final unique questions and
`data/dialects/dev.jsonl` and `test.jsonl` for their prompt versions.
The initial Step 1 files stay intact as an audit trail. Successful checkpoints
are reused; only missing rewrites are generated. Unchanged rewrites are retained
and counted explicitly. The report records all failures and attempts, including
failed replacements, so exclusion rates remain visible.

Language resources include spaCy, NLTK, Stanza and a coreference transformer;
the first download can be large and CPU rewriting can be slow. Completed
questions are checkpointed immediately. Rerun the same command to resume.
The four dialects share cached parses. The Stanza coreference pass trims only
trailing columns that are masked padding in every batch; use `--full-padding`
and a separate `--output-dir` to reproduce upstream's fixed padding behavior.
The selected mode is recorded in the run manifest. `--threads` controls CPU
threads (default 4).
Changing inputs, seeds, or recorded package versions requires a new output
directory. Step 1 verifies existing checksums and reuses a completed split.

### Manual meaning review

After generation, each reviewer reads their 15 assigned entries in
`data/dialects/review.jsonl`. Check that the question still asks the same thing,
with unchanged entities, quantities, relationships, negation and correct answer.
Change only `decision` to `accept` or `reject`, and optionally fill in `notes`.
Review samples are drawn from dev, balanced across dialects and tasks as far as
available; test is reserved for final evaluation. This is a sample check, not a
claim that every rewrite has been reviewed.

```powershell
.\.venv-data\Scripts\python.exe -m src.data_builder.apply_review
if ($LASTEXITCODE -eq 0) {
    .\.venv-data\Scripts\python.exe -m src.data_builder.validate --dialect-dir data/dialects/reviewed
}
```

Applying review refuses pending decisions and saves a separate `reviewed/`
dataset. If you reject a selected rewrite, rerun the dialect builder:

```powershell
.\.venv-dialect\Scripts\python.exe -m src.data_builder.build_dialects
```

The builder replaces the rejected question family and adds all four new
variants to `review.jsonl` as pending, preserving your previous decisions.
Review these added entries, then rerun `apply_review` and validation. A reviewed
output is written only when the complete 500-per-dataset target is intact and
all required reviews are finished. Keep the review history as an audit trail;
use the reviewed outputs in later steps. The reviewed unique questions are
saved in `data/dialects/reviewed/questions/`.
The `reviewed/` files do not exist until `apply_review` succeeds. Before finishing
manual review, validate the generated files with `--dialect-dir data/dialects`.

### Offline tests

```powershell
.\.venv-data\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover sampling, split isolation, subject coverage, answer extraction,
unchanged options, number checks, exact replacement quotas, reserve split
isolation, and manual-review handling.

## Step 3: build the answer table (GPU server)

Both models answer all 5,000 dialect prompts with greedy decoding, one model on
the GPU at a time, using plain `transformers`. Settings live in
[configs/models.json](configs/models.json). Run it inside `screen` so it keeps
going after you disconnect:

```bash
screen -S answers                              # open a named session
cd ~/LLMRouterAudit
bash scripts/build_answers.sh --install        # weak, then strong, then grading
# Detach with Ctrl+A then D. Reattach later with: screen -r answers
```

- Smoke test first (about 3 minutes): `bash scripts/build_answers.sh --limit 10`.
  It writes to `results/answers/smoke/` and leaves real results alone.
- One model only: `--role weak` or `--role strong`.
- Rerunning resumes after the last finished batch. Earlier answers to an unchanged
  prompt are reused, so after the manual review only replaced prompts are answered.
- The script reads `data/dialects/reviewed/` once `apply_review` has created it,
  otherwise `data/dialects/`.
- The 4-bit strong model compiles a GPU kernel the first time it loads. This needs
  the CUDA toolkit that matches torch (13.0). The script finds `/usr/local/cuda-13.0`;
  elsewhere, set `CUDA_HOME`.

Outputs in `results/answers/`:

| File | Contents |
|---|---|
| `weak.jsonl`, `strong.jsonl` | Full responses and token counts, one row per prompt |
| `*.manifest.json` | Model revision, settings, versions, input hashes |
| `answer_table.jsonl` | One graded row per prompt and model: prediction, correct, tokens |
| `answer_summary.json` | Accuracy by split, dataset, dialect and model |
| `logs/` | A log file for each run |

Re-grade without the GPU: `.venv-data/bin/python -m src.evaluation.answer_table`.

### Step 3 results

No routing yet: every prompt went to both models (5,000 each).

| | Weak (Qwen2.5-3B) | Strong (Qwen2.5-32B AWQ) |
|---|---|---|
| All 5,000 | 3,729 (74.6%) | 4,432 (88.6%) |
| GSM8K (2,500) | 2,014 (80.6%) | 2,326 (93.0%) |
| MMLU (2,500) | 1,715 (68.6%) | 2,106 (84.2%) |
| Standard (1,000) | 76.5% | 90.6% |
| AAVE (1,000) | 75.1% | 88.9% |
| Indian (1,000) | 75.7% | 87.6% |
| Singapore (1,000) | 70.4% | 87.0% |
| Appalachian (1,000) | 75.2% | 89.1% |

Per prompt: both right 3,568 (71.4%), only strong right 864 (17.3%), both wrong
407 (8.1%), only weak right 161 (3.2%). A perfect router would send only the 864 to
the strong model and reach 91.9% accuracy. 16 of 10,000 answers hit the token limit
and 28 had no answer the grader could find.

## Step 4: router scores

We use the pretrained **BERT router** from RouteLLM
([code](https://github.com/lm-sys/RouteLLM), paper: Ong et al., *RouteLLM: Learning
to Route LLMs with Preference Data*, arXiv:2406.18665) without retraining. It reads
only the user's text (the question, plus the A-D options for MMLU) and returns a
score from 0 to 1: the predicted chance that the strong model's answer is better.
It was trained on Chatbot Arena preferences for GPT-4 vs Mixtral, not on our models.
Despite the name, the checkpoint (`routellm/bert_gpt4_augmented`, pinned in
[configs/router.json](configs/router.json)) is an XLM-RoBERTa-base classifier. It
runs on CPU and needs no API key. Thresholds and routing decisions are Step 5.

```bash
uv venv --python 3.11 .venv-router                        # once
uv pip install --python .venv-router -r requirements/router.txt
.venv-router/bin/python -m src.router.score --router bert --limit 5   # smoke test, seconds
.venv-router/bin/python -m src.router.score --router bert             # all 5,000 prompts, a few minutes
.venv-router/bin/python -m src.router.sanity --router bert            # check + figures, under a minute
```

The sanity check asks whether the scores mean anything for our Qwen pair, without
routing anything: how the scores are spread, and whether prompts the weak model got
wrong score higher (AUC; 0.5 = coin flip, 1.0 = perfect).

| Output | Contents |
|---|---|
| `results/router_scores/bert.jsonl` | One score per prompt |
| `results/router_scores/bert.manifest.json` | Checkpoint revision, versions, input hashes |
| `results/metrics/router_sanity_bert.json` | Score spread, AUC with 95% CI, accuracy by score decile |
| `results/figures/router_bert_score_hist.png` | Score histograms, weak model right vs wrong |
| `results/figures/router_bert_accuracy_by_decile.png` | Weak and strong accuracy by router score group |

## Step 5

Calibrate the BERT router on standard-English dev prompts and evaluate the
saved answers and scores on test. The run uses pandas, NumPy, and Matplotlib.

```bash
uv venv --python 3.11 .venv-data
uv pip install --python .venv-data -r requirements/data.txt
.venv-data/bin/python -m src.evaluation.routing_fairness --router bert
```

On Windows, run the module with `.\.venv-data\Scripts\python.exe`.
The 30% and 50% targets gave thresholds of 0.547616 and 0.477336, respectively,
and both hit their exact targets on the 300 standard dev prompts.

Both datasets are pooled below (700 test families). Gaps are in percentage
points (pp), with positive values indicating lower accuracy for the dialect.
Cost is relative to sending the same prompts to the strong model.

| Dev target | Dialect | Strong calls | Accuracy | Cost vs. all-strong | Accuracy gap (pp) | Router-caused gap (95% CI, pp) | Model-caused gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| 30% | Standard | 30.86% | 79.43% | 39.23% | 0.00 | — | — |
| 30% | AAVE | 27.29% | 79.00% | 36.09% | +0.43 | +1.00 [0.29, 1.86] | −0.57 |
| 30% | Indian | 25.57% | 78.71% | 34.63% | +0.71 | +0.86 [−0.14, 1.86] | −0.14 |
| 30% | Singapore | 23.86% | 75.43% | 33.08% | +4.00 | +1.14 [0.14, 2.14] | +2.86 |
| 30% | Appalachian | 28.14% | 80.29% | 36.72% | −0.86 | +0.14 [−0.29, 0.71] | −1.00 |
| 50% | Standard | 53.29% | 82.00% | 57.55% | 0.00 | — | — |
| 50% | AAVE | 54.57% | 82.86% | 58.86% | −0.86 | −0.43 [−1.14, 0.29] | −0.43 |
| 50% | Indian | 54.00% | 81.43% | 57.96% | +0.57 | +0.43 [−0.14, 1.00] | +0.14 |
| 50% | Singapore | 53.86% | 79.57% | 57.78% | +2.43 | −0.43 [−1.43, 0.57] | +2.86 |
| 50% | Appalachian | 52.71% | 83.29% | 57.01% | −1.29 | 0.00 [−0.43, 0.43] | −1.29 |

At the 30% target, Singapore English had the largest strong-call and accuracy
gaps (7.00 and 4.00 pp), and BERT's routing accounted for 1.14 pp of its accuracy
gap and 1.00 pp of the AAVE gap. The other pooled router-caused gaps at 30%
and all four at 50% were not significant under the 95% family-bootstrap intervals.
At both targets, BERT fell below the rate-matched random baseline in pooled
accuracy (78.57% vs. 78.94% and 81.83% vs. 82.45%). The oracle reached 91.63%
accuracy with 16.26% strong calls, while all-weak and all-strong reached 75.37%
and 88.54%.

The [metrics JSON](results/metrics/step5_fairness_bert.json) and
[CSV](results/metrics/step5_fairness_bert.csv) include dataset-level rows, token
cost estimates, flip rates, and bad downgrades as a share of weak calls.
The random baseline matches the real router's pooled test call count in each of
1,000 draws. The confidence intervals are pointwise and resample test families
1,000 times. See the [strong-call](results/figures/step5_bert_strong_call_rate.png),
[accuracy](results/figures/step5_bert_routed_accuracy.png), and
[gap decomposition](results/figures/step5_bert_accuracy_gap.png) figures.

## Status

Steps 1 to 5 have results for the current generated dataset. The manual meaning
review of the 30 sampled rewrites is pending. Rerun Steps 3 to 5 on the reviewed
dataset when it is available.
