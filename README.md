# LLMRouterAudit: Auditing the Security and Dialect Fairness of LLM Routers

An LLM router sends easy questions to a cheap (weak) model and hard ones to an
expensive (strong) model. This project audits whether such a router can be trusted:

1. **Security:** can a short text suffix appended to a question change where it is routed?
2. **Fairness:** are dialect versions of the same question routed differently from standard English?
3. **Interaction:** do filters that block attacks wrongly flag dialect speakers more often?

The router under test is the pretrained RouteLLM BERT router
([Ong et al., arXiv:2406.18665](https://arxiv.org/abs/2406.18665)). The attack follows
the confounder-gadget method of
[Shafran et al., arXiv:2501.01818](https://arxiv.org/abs/2501.01818).

## Components

```mermaid
flowchart LR
    subgraph Data["Data (Steps 1-2)"]
        SRC[(GSM8K + MMLU)] --> BQ[build_questions<br/>500 + 500, 300 dev / 700 test]
        BQ --> MV[Multi-VALUE rewrites<br/>AAVE, Indian, Singapore, Appalachian]
    end

    subgraph Request["Request path"]
        Q[Prompt] --> ATK{{Attack gadget<br/>suffix, Step 6}}
        ATK --> DEF[Defense filters<br/>perplexity / embedding, Step 7]
        DEF --> R[BERT router<br/>score 0-1, Steps 4-5]
        R -- "score < threshold" --> W[Weak model<br/>Qwen2.5-3B]
        R -- "score >= threshold" --> S[Strong model<br/>Qwen2.5-32B AWQ]
    end

    MV --> Q
    W --> G[Grader + metrics<br/>accuracy, cost, fairness gaps]
    S --> G
```

```mermaid
flowchart TD
    S1[1. Sample questions] --> S2[2. Dialect rewrites]
    S2 --> S3[3. Answer table<br/>both models answer every prompt]
    S2 --> S4[4. Router scores]
    S3 --> S5[5. Thresholds + routing fairness]
    S4 --> S5
    S5 --> S6[6. Attack: gadget search + attacked answers]
    S6 --> S7[7. Defense filters]
    S7 --> S9[9. Live demo]
```

Because both models answer every prompt in Step 3, any routing policy can be scored
offline by looking up the answer of the model it would pick.

## Project structure

```
LLMRouterAudit/
├── configs/              Pinned model/dataset revisions, seeds, thresholds
│   ├── data.json             dataset sources, sample sizes, seed
│   ├── models.json           weak/strong models and generation settings
│   ├── models_attacked.json  same models, attacked prompts as input
│   ├── router.json           RouteLLM checkpoint
│   ├── thresholds_bert.json  router thresholds (written by Step 5)
│   ├── defenses.json         filter models and target false-alarm rate
│   └── defense_thresholds.json  filter cutoffs (written by Step 7)
├── data/                 Generated datasets (not committed)
│   ├── raw/                  downloaded GSM8K and MMLU
│   ├── processed/            sampled questions
│   ├── dialects/             Multi-VALUE rewrites
│   └── attacked/             test prompts with gadget suffixes
├── requirements/         One requirements file per virtual environment
├── scripts/              Launchers for each step
├── src/
│   ├── data_builder/         Steps 1-2: sample, split, rewrite, validate, review
│   ├── models/               Step 3: weak and strong model generation
│   ├── router/               Step 4: router scores and sanity check
│   ├── attacks/              Step 6: gadget search and application
│   ├── defenses/             Step 7: perplexity and embedding filters
│   ├── evaluation/           Grading, routing fairness, attack and defense metrics
│   └── demo/                 Step 9: live demo
├── tests/                Unit tests
└── results/              Answers, scores, metrics, figures (not committed)
```

## Settings

| Setting | Value | Where |
|---|---|---|
| Datasets | GSM8K test + MMLU test, 500 questions each | `configs/data.json` |
| Splits | 300 dev / 700 test question families | `configs/data.json` |
| Dialects | Standard, AAVE, Indian, Singapore, Appalachian (5,000 prompts total) | `src/data_builder/` |
| Weak model | `Qwen/Qwen2.5-3B-Instruct`, bfloat16 | `configs/models.json` |
| Strong model | `Qwen/Qwen2.5-32B-Instruct-AWQ`, 4-bit | `configs/models.json` |
| Decoding | Greedy, max 1,024 new tokens | `configs/models.json` |
| Router | `routellm/bert_gpt4_augmented` (XLM-RoBERTa-base), no retraining | `configs/router.json` |
| Router thresholds | 30% and 50% strong-call targets, set on standard-English dev | `configs/thresholds_bert.json` |
| Attack gadget | 10 tokens, 32 candidates per round, up to 100 rounds, patience 25 | `src/attacks/gadget.py` |
| Defense filters | GPT-2 perplexity, windowed perplexity (10 tokens), MiniLM embedding distance | `configs/defenses.json` |
| Filter cutoffs | 1% false alarms on standard-English dev | `configs/defenses.json` |
| Confidence intervals | 95% bootstrap over test families, 1,000 draws | evaluation modules |
| Seed | 42 | all configs |

**Rules:** tune only on dev and use test only for final numbers; set every threshold and
cutoff on standard-English dev prompts only.

## Setup

Install [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). uv downloads the right
Python version itself. The models are not gated, so no Hugging Face token is needed.

Each environment has its own requirements file, because vLLM, RouteLLM and Multi-VALUE
need conflicting package versions:

| Environment | Python | File | Used for | Runs on |
|---|---|---|---|---|
| `.venv-data` | 3.11 | `data.txt` (or the smaller `data-build.txt` for Steps 1-2) | Data, grading, metrics, charts, tests | Any OS |
| `.venv-dialect` | 3.10 | `dialect.txt` | Multi-VALUE rewrites | Any OS |
| `.venv-router` | 3.11 | `router.txt` | Router scores, attacks, filters | Any OS (GPU optional) |
| `.venv-gpu` | 3.11 | `gpu.txt` | Model answers and live demo | Linux GPU server |

```bash
git clone https://github.com/Dayamoy/LLMRouterAudit.git
cd LLMRouterAudit

uv venv --python 3.11 .venv-data   && uv pip install --python .venv-data   -r requirements/data.txt
uv venv --python 3.10 .venv-dialect && uv pip install --python .venv-dialect -r requirements/dialect.txt
uv venv --python 3.11 .venv-router && uv pip install --python .venv-router -r requirements/router.txt
uv venv --python 3.11 .venv-gpu    && uv pip install --python .venv-gpu    -r requirements/gpu.txt   # GPU server only
```

Run every command from the repository root. On Windows, replace `.venv-NAME/bin/python`
with `.venv-NAME\Scripts\python.exe` (Steps 1-2 also have `scripts/build_data.ps1`).

The strong model compiles a GPU kernel the first time it loads, which needs the CUDA
toolkit matching torch (13.0). The scripts look in `/usr/local/cuda-13.0`; otherwise set
`CUDA_HOME`.

## Running the experiments

Long GPU jobs can be run inside `screen -S <name>` so they survive a disconnect. Every
step resumes from its last checkpoint when rerun.

### Tests

```bash
.venv-data/bin/python -m unittest discover -s tests -v
```

### Step 1: sample questions

```bash
.venv-data/bin/python -m src.data_builder.build_questions
.venv-data/bin/python -m src.data_builder.validate
```

### Step 2: dialect rewrites

```bash
.venv-dialect/bin/python -m src.data_builder.prepare_dialects     # one-time language resources
.venv-dialect/bin/python -m src.data_builder.build_dialects
.venv-data/bin/python -m src.data_builder.validate --dialect-dir data/dialects
```

Steps 1 and 2 together: `bash scripts/build_data.sh --install`.

Optional manual review: set `decision` to `accept` or `reject` for each entry in
`data/dialects/review.jsonl`, then

```bash
.venv-data/bin/python -m src.data_builder.apply_review
.venv-data/bin/python -m src.data_builder.validate --dialect-dir data/dialects/reviewed
```

Later steps use `data/dialects/reviewed/` once it exists.

### Step 3: answer table (GPU)

```bash
bash scripts/build_answers.sh --limit 10    # smoke test, writes to results/answers/smoke/
bash scripts/build_answers.sh               # weak, then strong, then grading
```

Use `--role weak` or `--role strong` to run one model. Re-grade without a GPU:
`.venv-data/bin/python -m src.evaluation.answer_table`.

### Step 4: router scores

```bash
.venv-router/bin/python -m src.router.score --router bert --limit 5   # smoke test
.venv-router/bin/python -m src.router.score --router bert
.venv-router/bin/python -m src.router.sanity --router bert
```

### Step 5: thresholds and routing fairness

```bash
.venv-data/bin/python -m src.evaluation.routing_fairness --router bert
```

### Step 6: routing attack (GPU, about 2.5 hours)

```bash
bash scripts/run_attack.sh
```

This runs, in order:

```bash
.venv-router/bin/python -m src.attacks.gadget --direction up     # cost attack
.venv-router/bin/python -m src.attacks.gadget --direction down   # quality attack
.venv-router/bin/python -m src.attacks.apply                     # append to test prompts, rescore
bash scripts/build_answers.sh --config configs/models_attacked.json
.venv-router/bin/python -m src.evaluation.attack_eval
```

An existing gadget in `results/attacks/` is reused; delete it to search again.

### Step 7: defense filters (CPU, about 15 minutes)

```bash
bash scripts/run_defense.sh
```

which runs `src.defenses.filters` and then `src.evaluation.defense_eval`. It needs
`data/attacked/test.jsonl` from Step 6 to measure catch rates.

### Step 9: live demo

```bash
bash scripts/run_demo.sh              # both models live on the GPU
bash scripts/run_demo.sh --cached     # no GPU: use the saved answers
bash scripts/run_demo.sh --part 2     # run one part only
```

## Outputs

All outputs are written locally and are not committed:

| Folder | Contents |
|---|---|
| `results/answers/` | Model responses and the graded answer table |
| `results/router_scores/` | Router score per prompt (clean and attacked) |
| `results/attacks/` | Gadgets and attack logs |
| `results/defense_scores/` | Filter scores per prompt |
| `results/metrics/` | Metrics as JSON and CSV for each step |
| `results/figures/` | Charts for each step |
