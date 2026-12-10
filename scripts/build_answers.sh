#!/usr/bin/env bash
# Step 3 on the Linux GPU server: the weak and then the strong model answer all
# 5,000 dialect prompts, one model on the GPU at a time, then everything is graded.
# Run as: bash scripts/build_answers.sh [--install] [--role all|weak|strong] [--limit N] [--config PATH]
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/build_answers.sh [--install] [--role all|weak|strong] [--limit N] [--config PATH]
  --install   Create .venv-gpu if missing and install requirements/gpu.txt.
  --role      Which model to run (default: all = weak, then strong).
  --limit N   Smoke test: only the first N question families (5 prompts each),
              written to results/answers/smoke/ so real results are untouched.
  --config    Model config (default configs/models.json). Step 6 attacked prompts:
              configs/models_attacked.json, written to results/answers/attacked/.
  --help      Show this help.
Rerunning resumes from the last finished batch. Output goes to results/answers/
and a log to results/answers/logs/.
HELP
}

install=0
role=all
limit=''
config=configs/models.json
while [[ $# -gt 0 ]]; do
    case "$1" in
        --install) install=1; shift ;;
        --role|--limit|--config)
            if [[ $# -lt 2 ]]; then echo "Missing value after $1" >&2; exit 2; fi
            case "$1" in
                --role) role="$2" ;;
                --limit) limit="$2" ;;
                --config) config="$2" ;;
            esac
            shift 2
            ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$role" in
    all|weak|strong) ;;
    *) echo '--role must be all, weak, or strong' >&2; exit 2 ;;
esac
if [[ -n "$limit" && ! "$limit" =~ ^[1-9][0-9]*$ ]]; then
    echo '--limit must be a positive whole number' >&2; exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
gpu_python='./.venv-gpu/bin/python'

if [[ "$install" -eq 1 ]]; then
    if ! command -v uv >/dev/null 2>&1; then
        echo 'Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh' >&2
        exit 1
    fi
    if [[ ! -x "$gpu_python" ]]; then
        uv --cache-dir .cache/uv venv --python 3.11 .venv-gpu
    fi
    UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" \
        uv --cache-dir .cache/uv pip install --python "$gpu_python" -r requirements/gpu.txt
fi
if [[ ! -x "$gpu_python" ]]; then
    echo 'Missing .venv-gpu/bin/python. Rerun with --install.' >&2
    exit 1
fi

# The 4-bit strong model compiles a GPU kernel on first load. That needs nvcc from a
# CUDA toolkit matching torch's CUDA version, plus ninja from the venv.
torch_cuda="$("$gpu_python" -c 'import torch; print(torch.version.cuda or "")')"
if [[ -z "${CUDA_HOME:-}" ]]; then
    for candidate in "/usr/local/cuda-$torch_cuda" /usr/local/cuda; do
        if [[ -x "$candidate/bin/nvcc" ]]; then CUDA_HOME="$candidate"; break; fi
    done
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
elif [[ "$role" != weak ]]; then
    echo "Warning: no CUDA $torch_cuda toolkit found; the strong model may fail to load." >&2
    echo "Set CUDA_HOME to the toolkit folder (the one containing bin/nvcc)." >&2
fi
export PATH="$PWD/.venv-gpu/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

if [[ ! -f "$config" ]]; then echo "No config file: $config" >&2; exit 2; fi
answer_dir="$("$gpu_python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["output_dir"])' "$config")"
limit_args=()
if [[ -n "$limit" ]]; then
    answer_dir="$answer_dir/smoke"
    limit_args=(--limit "$limit")
fi
mkdir -p "$answer_dir/logs"
log="$answer_dir/logs/build_answers_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$log") 2>&1
echo "Log: $log"
echo "Started $(date) | role=$role ${limit:+limit=$limit} | config=$config | CUDA_HOME=${CUDA_HOME:-none}"

roles=(weak strong)
if [[ "$role" != all ]]; then roles=("$role"); fi
for current in "${roles[@]}"; do
    echo
    echo "=== $current model: $(date) ==="
    "$gpu_python" -m src.models.generate --role "$current" --config "$config" "${limit_args[@]}"
done

echo
echo "=== Grading: $(date) ==="
"$gpu_python" -m src.evaluation.answer_table --answer-dir "$answer_dir" --config "$config"
echo "Finished $(date)"
