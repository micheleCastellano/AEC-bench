#!/bin/bash
# One-time environment setup on the cluster (run on a login node or inside an interactive job).
#
#   bash methods/relationformer/scripts/setup_env.sh
#
# Modules, compilers, CUDA architectures and the PyTorch index are set in scripts/cluster_env.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # repository root
METHOD=relationformer NO_VENV=1 source scripts/cluster_env.sh   # venv: methods/relationformer/.venv

if [ ! -e "$ENV_DIR/bin/python" ]; then
    uv venv --managed-python --python 3.11 "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
uv pip install --python "$ENV_DIR/bin/python" torch torchvision --index-url "$TORCH_INDEX"
uv pip install --python "$ENV_DIR/bin/python" -r methods/relationformer/requirements.txt ninja setuptools
# shared aec2graph package with the test tools (editable: changes are picked up without reinstalling)
uv pip install --python "$ENV_DIR/bin/python" --no-build-isolation -e ".[torch,dev]"

# compiled multi-scale deformable attention (FORCE_CUDA allows building without a visible GPU)
(cd methods/relationformer/models/ops && FORCE_CUDA=1 python setup.py build install)

# ImageNet weights of the backbone: compute nodes often have no internet access
python -c "import torchvision; torchvision.models.resnet101(weights='IMAGENET1K_V1')"
python -m pytest -q tests methods/relationformer
