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

Use three separate environments, because vLLM, RouteLLM, and Multi-VALUE have
conflicting dependencies. Install [uv](https://docs.astral.sh/uv/) first. Run all
commands from the repo root.

### Request model access first

Access is approved manually, so each person should request it on Hugging Face now:

- [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Llama 3.3 70B Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)

### 1. Data and analysis (any computer)

```bash
uv venv --python 3.11 .venv-data
uv pip install --python .venv-data/bin/python datasets pandas sentence-transformers
.venv-data/bin/python -c "from datasets import load_dataset; print(load_dataset('openai/gsm8k', 'main', split='test'))"
```

### 2. Dialect rewrites (any computer)

The version limits and `pip` are required.

```bash
uv venv --python 3.10 .venv-dialect
uv pip install --python .venv-dialect/bin/python value-nlp pip "numpy<2" "torch<2.6" "transformers<4.46" "peft<0.14" "setuptools<81" "click<8.2"
.venv-dialect/bin/python -m spacy download en_core_web_sm
.venv-dialect/bin/python -m nltk.downloader wordnet cmudict omw-1.4
.venv-dialect/bin/python -c "from multivalue import Dialects; print(Dialects.IndianDialect().transform('She eats 3 and bakes with 4.'))"
```

Classes: `AfricanAmericanVernacular`, `IndianDialect`,
`ColloquialSingaporeDialect`, `AppalachianDialect`.

### 3. Models (GPU cluster, Linux)

```bash
uv venv --python 3.11 .venv-gpu
uv pip install --python .venv-gpu/bin/python vllm
.venv-gpu/bin/hf auth login
```

RouteLLM goes in its own environment when we reach Step 4.

## Rules

- Tune on dev only. Use test only for final numbers.
- Set filter cutoffs on standard English dev questions only.
- Never commit API keys or tokens.
- Work on a branch and open a pull request.

## Status

Base structure only. Next: build the question set (Step 1 of the project plan).
