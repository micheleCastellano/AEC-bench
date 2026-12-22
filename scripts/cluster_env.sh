#!/bin/bash
# Cluster-specific environment, sourced by every setup/SLURM script (run them from the repository root):
#
#   source scripts/cluster_env.sh                         # modules, CUDA toolchain, shared venv (.venv)
#   METHOD=modpipe source scripts/cluster_env.sh          # ... venv of a method (methods/<METHOD>/.venv)
#   NO_VENV=1 source scripts/cluster_env.sh               # modules and CUDA toolchain only (before the venv exists)
#
# Venvs: .venv is the shared venv (preprocessing, evaluation, comparison: no PyTorch needed), every method has
# its own methods/<name>/.venv. If a method venv does not exist yet, .venv is used (single venv of older setups).
#
# Adapt the defaults below to your cluster ("module avail cuda gcc") or override them with environment variables.
CUDA_MODULE=${CUDA_MODULE:-nvhpc-hpcx-cuda12/25.1}
GCC_MODULE=${GCC_MODULE:-gcc/12.4.0}
# Preserve explicit overrides: loading NVHPC otherwise replaces CC/CXX with
# NVIDIA's nvc/nvc++, which cannot compile PyTorch/Triton C++ helpers.
CC_OVERRIDE=${CC-}
CXX_OVERRIDE=${CXX-}
CUDAHOSTCXX_OVERRIDE=${CUDAHOSTCXX-}
export CUDA_HOME=${CUDA_HOME:-/share/apps/hpc_sdk/Linux_x86_64/25.1/cuda/12.6}
# GPU architectures of the deformable attention kernel (e.g. 8.0 A100, 8.6 A40, 9.0 H100, 12.0 Blackwell)
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.6"}
# PyTorch wheels: must match the CUDA version of CUDA_HOME
export TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
if [ -z "${ENV_DIR:-}" ]; then
    if [ -n "${METHOD:-}" ] && { [ -d "methods/$METHOD/.venv" ] || [ -n "${NO_VENV:-}" ]; }; then
        ENV_DIR=methods/$METHOD/.venv
    else
        ENV_DIR=.venv
    fi
fi
export ENV_DIR

if command -v module >/dev/null 2>&1; then
    module load "$CUDA_MODULE"
    module load "$GCC_MODULE"
fi
export CC=${CC_OVERRIDE:-/share/apps/gcc/12.4.0/bin/gcc}
export CXX=${CXX_OVERRIDE:-/share/apps/gcc/12.4.0/bin/g++}
export CUDAHOSTCXX=${CUDAHOSTCXX_OVERRIDE:-$CXX}
if [ -z "${NO_VENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$ENV_DIR/bin/activate"
fi
