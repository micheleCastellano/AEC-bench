#!/bin/bash
# Reproducible local pipeline for Relationformer on an NVIDIA GPU.
#
# Environment overrides:
#   ENV_DIR, TORCH_INDEX, EXP, BATCH, WORKERS, DEFORM_ATTN_IMPL
set -euo pipefail

cd "$(dirname "$0")"

ENV_DIR=${ENV_DIR:-methods/relationformer/.venv}
ENV_DIR=$(realpath -m "$ENV_DIR")
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}
EXP=${EXP:-run1}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-8}
DATA_ROOT=${DATA_ROOT:-./data/aec_graphs}
CHECKPOINT_DIR="trained_weights/relationformer/runs/$EXP"
RESULTS_DIR="results/relationformer/$EXP"

mkdir -p logs

echo ">>> GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo ">>> Creating venv: $ENV_DIR"
    uv venv --managed-python --python 3.11 "$ENV_DIR"
else
    echo ">>> Reusing venv: $ENV_DIR"
fi

echo ">>> Installing PyTorch from $TORCH_INDEX"
uv pip install --python "$ENV_DIR/bin/python" torch torchvision --index-url "$TORCH_INDEX"
uv pip install --python "$ENV_DIR/bin/python" \
    -r methods/relationformer/requirements.txt ninja setuptools
uv pip install --python "$ENV_DIR/bin/python" --no-build-isolation -e ".[torch,dev]"

"$ENV_DIR/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the new venv")
torch.empty(1, device="cuda")
print(
    f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | "
    f"GPU {torch.cuda.get_device_name(0)}"
)
PY

if "$ENV_DIR/bin/python" -c "import MultiScaleDeformableAttention" >/dev/null 2>&1; then
    echo ">>> Reusing compiled deformable-attention operator"
else
    NVCC=${NVCC:-}
    if [ -z "$NVCC" ]; then
        NVCC=$(command -v nvcc || true)
    fi
    if [ -n "$NVCC" ] && [ -n "${CUDA_HOME:-}" ]; then
        echo ">>> Compiling deformable-attention operator with $NVCC"
        (
            cd methods/relationformer/models/ops
            FORCE_CUDA=1 "$ENV_DIR/bin/python" setup.py build install
        )
    else
        echo ">>> nvcc/CUDA_HOME unavailable; using the supported PyTorch deformable-attention fallback"
    fi
fi

echo ">>> Running preprocessing into $DATA_ROOT"
"$ENV_DIR/bin/python" -m aec2graph.preprocess --out "$DATA_ROOT" --workers "$WORKERS"

RESUME=()
if [ -f "$CHECKPOINT_DIR/last.pt" ]; then
    RESUME=(--resume "$CHECKPOINT_DIR/last.pt")
    echo ">>> Resuming experiment $EXP from $CHECKPOINT_DIR/last.pt"
fi

echo ">>> Starting training: experiment=$EXP batch=$BATCH workers=$WORKERS"
"$ENV_DIR/bin/python" -m methods.relationformer.train \
    --exp-name "$EXP" \
    --batch-size "$BATCH" \
    --workers "$WORKERS" \
    --amp bf16 \
    "${RESUME[@]}"

CHECKPOINT="$CHECKPOINT_DIR/best.pt"
if [ ! -f "$CHECKPOINT" ]; then
    echo "Training did not produce $CHECKPOINT" >&2
    exit 1
fi

echo ">>> Evaluating $CHECKPOINT on the test split"
"$ENV_DIR/bin/python" -m methods.relationformer.evaluate \
    --checkpoint "$CHECKPOINT" \
    --split test \
    --batch-size "$BATCH" \
    --workers "$WORKERS" \
    --out "$RESULTS_DIR" \
    --save-graphs

echo ">>> Pipeline completed. Results: $RESULTS_DIR"
