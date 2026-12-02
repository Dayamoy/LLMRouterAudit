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
| `src/models/` | Run the 8B and 70B models, build the answer table |
| `src/router/` | RouteLLM scores and thresholds |
| `src/attacks/` | Suffix search |
| `src/defenses/` | Perplexity and embedding filters |
| `src/fixes/` | Rewrite first, cheap model first |
| `src/gateway/` | Live API and request logs |
| `src/evaluation/` | Grading, metrics, bootstrap intervals, charts |
| `configs/` | Model names, thresholds, seeds |
| `scripts/` | GPU cluster jobs |
| `results/` | Answers, router scores, metrics, figures |
| `tests/` | Tests |

## Setup

Each environment has its own file in [requirements/](requirements/), because vLLM,
RouteLLM, and Multi-VALUE need conflicting versions. Run all commands from the repo root.

| File | Python | Used for | Where |
|---|---|---|---|
| `data.txt` | 3.11 | Data, grading, filters, metrics, charts | Mac, Windows, Linux |
| `dialect.txt` | 3.10 | Multi-VALUE rewrites | Mac, Windows, Linux |
| `router.txt` | 3.11 | RouteLLM scores (Step 4) | Mac, Windows, Linux |
| `gpu.txt` | 3.11 | vLLM models and gateway | Linux GPU server only |

### 0. Before anything

1. Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
   - Mac: `brew install uv`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, then reopen the terminal.
2. Make a [Hugging Face](https://huggingface.co/join) account and request access to both
   models now (approval is manual):
   - [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
   - [Llama 3.3 70B Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)

uv downloads the right Python version by itself, so no separate Python install is needed.

To run Python in an environment, use `.venv-NAME/bin/python` on Mac and Linux and
`.venv-NAME\Scripts\python` on Windows. The examples below use the Mac form.

### 1. Data and analysis

```bash
uv venv --python 3.11 .venv-data
uv pip install --python .venv-data -r requirements/data.txt
.venv-data/bin/python -c "from datasets import load_dataset; print(load_dataset('openai/gsm8k', 'main', split='test'))"
```

### 2. Dialect rewrites

```bash
uv venv --python 3.10 .venv-dialect
uv pip install --python .venv-dialect -r requirements/dialect.txt
.venv-dialect/bin/python -m spacy download en_core_web_sm
.venv-dialect/bin/python -m nltk.downloader wordnet cmudict omw-1.4
.venv-dialect/bin/python -c "from multivalue import Dialects; print(Dialects.IndianDialect().transform('She eats 3 and bakes with 4.'))"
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
.venv-gpu/bin/hf auth login
```

## Rules

- Tune on dev only. Use test only for final numbers.
- Set filter cutoffs on standard English dev questions only.
- Never commit API keys or tokens.
- Work on a branch and open a pull request.

## Status

Base structure only. Next: build the question set (Step 1 of the project plan).
