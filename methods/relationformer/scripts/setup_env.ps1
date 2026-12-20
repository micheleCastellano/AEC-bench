# Local setup on Windows (PowerShell), from the repository root:
#
#   powershell -ExecutionPolicy Bypass -File methods\relationformer\scripts\setup_env.ps1
#   powershell -ExecutionPolicy Bypass -File methods\relationformer\scripts\setup_env.ps1 -TorchIndex https://download.pytorch.org/whl/cu126
#
# Creates .venv (single venv: shared aec2graph package + Relationformer). The PyTorch index must match the
# GPU: RTX 50xx (Blackwell) GPUs need CUDA >= 12.8. The compiled deformable attention is optional: without it
# the slower PyTorch implementation is used. To build it, run the commands printed at the end in a
# "x64 Native Tools Command Prompt for VS" (or after vcvars64.bat).
param(
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu128',
    [string]$EnvDir = '.venv'
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..\..\..')
$python = Join-Path $EnvDir 'Scripts\python.exe'

if (-not (Test-Path $python)) { uv venv --python 3.12 $EnvDir }
uv pip install --python $python torch torchvision --index-url $TorchIndex
uv pip install --python $python -r methods\relationformer\requirements.txt ninja setuptools
uv pip install --python $python -e '.[torch,dev]'

& $python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
& $python -c "import torchvision; torchvision.models.resnet101(weights='IMAGENET1K_V1')"
& $python -m pytest -q tests methods\relationformer

Write-Host ''
Write-Host 'Optional, compiled deformable attention (Visual Studio prompt with the venv active):'
Write-Host '  cd methods\relationformer\models\ops'
Write-Host '  set TORCH_CUDA_ARCH_LIST=12.0'
Write-Host '  python setup.py build install'
