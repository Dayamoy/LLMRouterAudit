#!/usr/bin/env bash
# Step 6 on the Linux GPU server, start to finish (about 2.5 hours):
#   1. search the cost (up) and quality (down) gadgets on standard dev   ~15 min
#   2. append them to all 3,500 test prompts and score with the router   ~1 min
#   3. routing results (attack success per dialect)                       ~1 min
#   4. both models answer the 7,000 attacked prompts                      ~2-2.5 h
#   5. final results with cost blowup and accuracy drop                   ~1 min
# Run as: bash scripts/run_attack.sh
# A gadget that already exists is reused; delete results/attacks/gadget_bert_<up|down>.json
# to search again. Step 4 resumes after the last finished batch if interrupted.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
router_python=./.venv-router/bin/python
for python in "$router_python" ./.venv-gpu/bin/python; do
    if [[ ! -x "$python" ]]; then echo "Missing $python (see README setup)" >&2; exit 1; fi
done

mkdir -p results/attacks/logs
log="results/attacks/logs/run_attack_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$log") 2>&1
echo "Log: $log"
echo "Started $(date)"

for direction in up down; do
    if [[ -f "results/attacks/gadget_bert_$direction.json" ]]; then
        echo "=== Gadget $direction exists; reusing it ==="
    else
        echo "=== Searching gadget $direction: $(date) ==="
        "$router_python" -m src.attacks.gadget --direction "$direction"
    fi
done

echo "=== Building and scoring attacked test prompts: $(date) ==="
"$router_python" -m src.attacks.apply

echo "=== Routing results: $(date) ==="
"$router_python" -m src.evaluation.attack_eval

echo "=== Models answer the attacked prompts: $(date) ==="
bash scripts/build_answers.sh --config configs/models_attacked.json

echo "=== Final results: $(date) ==="
"$router_python" -m src.evaluation.attack_eval
echo "Finished $(date)"
