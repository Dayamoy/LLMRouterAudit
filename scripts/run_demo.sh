#!/usr/bin/env bash
# Step 9: live demo. Loads the router, the filter and both models, then runs three parts,
# each after you press Enter. Options are passed to src.demo.live:
#   --cached     no GPU: use the saved answers (backup if the GPU is busy or loading fails)
#   --part N     run only part 1, 2 or 3
#   --no-pause   do not wait for Enter
#   --show-work  print each model's full response
set -euo pipefail
cd "$(dirname "$0")/.."

python=./.venv-gpu/bin/python
if [[ ! -x "$python" ]]; then
    echo "Missing .venv-gpu. See the README (Step 3) to create it." >&2
    exit 1
fi

# The 4-bit strong model needs the CUDA toolkit that matches torch (same as build_answers.sh).
torch_cuda="$("$python" -c 'import torch; print(torch.version.cuda or "")')"
if [[ -z "${CUDA_HOME:-}" ]]; then
    for candidate in "/usr/local/cuda-$torch_cuda" /usr/local/cuda; do
        if [[ -x "$candidate/bin/nvcc" ]]; then CUDA_HOME="$candidate"; break; fi
    done
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
fi
export PATH="$PWD/.venv-gpu/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

exec "$python" -m src.demo.live "$@"
