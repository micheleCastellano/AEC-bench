#!/bin/bash
# One-time setup of the shared venv (.venv): preprocessing, evaluation and comparison of saved predictions.
# It needs no PyTorch and no GPU; every method has its own venv (methods/<name>/scripts/setup_env.sh).
#
#   bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root
ENV_DIR=${ENV_DIR:-.venv}

if [ ! -e "$ENV_DIR/bin/python" ]; then
    uv venv --managed-python --python 3.11 "$ENV_DIR"
fi
uv pip install --python "$ENV_DIR/bin/python" -e ".[dev]"
"$ENV_DIR/bin/python" -m pytest -q tests
