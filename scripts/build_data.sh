#!/usr/bin/env bash
# macOS/Linux launcher. Run as: bash scripts/build_data.sh --install
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/build_data.sh [--install] [--step all|questions|dialects]
  --install   Create missing virtual environments, install dependencies,
              and prepare language resources when running dialects.
  --step      Select a step (default: all). Dialects also checks the input pool.
  --help      Show this help.
HELP
}

install=0
step=all
while [[ $# -gt 0 ]]; do
    case "$1" in
        --install) install=1; shift ;;
        --step)
            if [[ $# -lt 2 ]]; then
                echo 'Missing value after --step' >&2
                exit 2
            fi
            step="$2"
            shift 2
            ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$step" in
    all|questions|dialects) ;;
    *) echo '--step must be all, questions, or dialects' >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
data_python='./.venv-data/bin/python'
dialect_python='./.venv-dialect/bin/python'

if [[ "$install" -eq 1 ]]; then
    if ! command -v uv >/dev/null 2>&1; then
        echo 'Install uv first; see the Mac setup instructions in README.md.' >&2
        exit 1
    fi
    if [[ ! -x "$data_python" ]]; then
        uv --cache-dir .cache/uv venv --python 3.11 .venv-data
    fi
    uv --cache-dir .cache/uv pip install --python "$data_python" -r requirements/data-build.txt
    if [[ "$step" != questions ]]; then
        if [[ ! -x "$dialect_python" ]]; then
            uv --cache-dir .cache/uv venv --python 3.10 .venv-dialect
        fi
        uv --cache-dir .cache/uv pip install --python "$dialect_python" -r requirements/dialect.txt
        "$dialect_python" -m src.data_builder.prepare_dialects
    fi
fi

if [[ ! -x "$data_python" ]]; then
    echo 'Missing .venv-data/bin/python. Rerun with --install.' >&2
    exit 1
fi
if [[ "$step" != questions && ! -x "$dialect_python" ]]; then
    echo 'Missing .venv-dialect/bin/python. Rerun with --install.' >&2
    exit 1
fi

"$data_python" -m src.data_builder.build_questions
"$data_python" -m src.data_builder.validate
if [[ "$step" != questions ]]; then
    "$dialect_python" -m src.data_builder.build_dialects
    "$data_python" -m src.data_builder.validate --dialect-dir data/dialects
fi
