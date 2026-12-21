#!/bin/bash
# Install the local CUDA 12.9 compiler and Relationformer CUDA operator.
# This script does not start training and does not allocate GPU memory.
set -euo pipefail

cd "$(dirname "$0")"

ENV_DIR=${ENV_DIR:-methods/relationformer/.venv}
ENV_DIR=$(realpath -m "$ENV_DIR")
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
CUDA_PREFIX=${CUDA_PREFIX:-"$PWD/.cuda-12.9"}
TOOLS_DIR="$PWD/.cuda-tools"
MAMBA_ROOT_PREFIX="$TOOLS_DIR/mamba-root"
MICROMAMBA="$TOOLS_DIR/bin/micromamba"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required but was not found in PATH" >&2
    exit 1
fi

if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo ">>> Creating venv: $ENV_DIR"
    uv venv --managed-python --python 3.11 "$ENV_DIR"
else
    echo ">>> Reusing venv: $ENV_DIR"
fi

echo ">>> Installing PyTorch and project dependencies"
uv pip install --python "$ENV_DIR/bin/python" torch torchvision --index-url "$TORCH_INDEX"
uv pip install --python "$ENV_DIR/bin/python" \
    -r methods/relationformer/requirements.txt ninja setuptools
uv pip install --python "$ENV_DIR/bin/python" --no-build-isolation -e ".[torch,dev]"

if [ ! -x "$CUDA_PREFIX/bin/nvcc" ]; then
    mkdir -p "$TOOLS_DIR"
    if [ ! -x "$MICROMAMBA" ]; then
        echo ">>> Downloading micromamba"
        python3 - "$TOOLS_DIR/micromamba.tar.bz2" <<'PY'
import pathlib
import sys
import urllib.request

pathlib.Path(sys.argv[1]).write_bytes(
    urllib.request.urlopen("https://micro.mamba.pm/api/micromamba/linux-64/latest", timeout=60).read()
)
PY
        tar -xjf "$TOOLS_DIR/micromamba.tar.bz2" -C "$TOOLS_DIR" bin/micromamba
        chmod +x "$MICROMAMBA"
    fi

    echo ">>> Installing CUDA 12.9 compiler into $CUDA_PREFIX"
    if [ -d "$CUDA_PREFIX/conda-meta" ]; then
        MAMBA_ROOT_PREFIX="$MAMBA_ROOT_PREFIX" "$MICROMAMBA" install -y \
            -p "$CUDA_PREFIX" -c nvidia -c conda-forge cuda-nvcc=12.9.86
    else
        MAMBA_ROOT_PREFIX="$MAMBA_ROOT_PREFIX" "$MICROMAMBA" create -y \
            -p "$CUDA_PREFIX" -c nvidia -c conda-forge cuda-nvcc=12.9.86
    fi
else
    echo ">>> Reusing CUDA toolkit: $CUDA_PREFIX"
fi

export CUDA_HOME="$CUDA_PREFIX"
export PATH="$CUDA_HOME/bin:$CUDA_HOME/nvvm/bin:$ENV_DIR/bin:$PATH"
NVIDIA_INCLUDE_DIRS=(
    "$CUDA_HOME/targets/x86_64-linux/include"
    "$CUDA_HOME/include"
    "$ENV_DIR"/lib/python3.*/site-packages/nvidia/*/include
)
NVIDIA_INCLUDE_PATH=$(IFS=:; echo "${NVIDIA_INCLUDE_DIRS[*]}")
export CPATH="${NVIDIA_INCLUDE_PATH}${CPATH:+:$CPATH}"

echo ">>> Compiler:"
nvcc --version

echo ">>> Building MultiScaleDeformableAttention"
(
    cd methods/relationformer/models/ops
    FORCE_CUDA=1 "$ENV_DIR/bin/python" setup.py build install
)

"$ENV_DIR/bin/python" - <<'PY'
import torch
import MultiScaleDeformableAttention as op

print(f"Relationformer CUDA operator ready: {op.__file__}")
print(f"PyTorch {torch.__version__} | CUDA runtime {torch.version.cuda}")
PY

echo ">>> Installation complete"
echo ">>> Start the pipeline with: bash run_relationformer_pipeline.sh"
