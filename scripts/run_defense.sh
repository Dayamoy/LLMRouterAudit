#!/usr/bin/env bash
# Step 7 on the server, CPU only (about 15 minutes). Safe to run while a GPU job is running.
#   1. score every clean and attacked prompt with the perplexity and embedding filters
#   2. set cutoffs on standard-English dev, then false alarms and catch rates on test
# Needs data/attacked/test.jsonl from Step 6 (scripts/run_attack.sh writes it in its first
# 15 minutes). Without it, only false alarms on clean prompts are measured.
# Run as: bash scripts/run_defense.sh
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python=./.venv-router/bin/python
if [[ ! -x "$python" ]]; then echo "Missing $python (see README setup)" >&2; exit 1; fi

mkdir -p results/defense_scores/logs
log="results/defense_scores/logs/run_defense_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$log") 2>&1
echo "Log: $log"
echo "Started $(date)"

# Hide the GPU so the filters stay on the CPU and never compete with a GPU job.
export CUDA_VISIBLE_DEVICES=""
echo "=== Filter scores (CPU): $(date) ==="
"$python" -m src.defenses.filters --threads 8
echo "=== Defense results: $(date) ==="
"$python" -m src.evaluation.defense_eval
echo "Finished $(date)"
