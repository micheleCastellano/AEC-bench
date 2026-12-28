[CmdletBinding()]
param(
    [ValidateSet('current', 'by-verification')]
    [string]$Split = 'by-verification',
    [ValidateRange(1, 10000)]
    [int]$Epochs = 100,
    [ValidateRange(1, 1024)]
    [int]$Batch = 2,
    [ValidateRange(32, 8192)]
    [int]$ImageSize = 1024,
    [ValidateRange(0, 64)]
    [int]$Workers = 0,
    [ValidateRange(0, 63)]
    [int]$Device = 0,
    [string]$Model = 'yolo11s.pt',
    [switch]$Evaluate
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

if ($ImageSize % 32 -ne 0) {
    throw '-ImageSize must be a multiple of 32.'
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $python = Join-Path $PWD.Path '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Missing $python. Set up the project's .venv with CUDA-enabled PyTorch and torchvision first."
    }
    Invoke-Checked $python @('-c', @'
import sys
import torch
import torchvision

device = int(sys.argv[1])
if not torch.cuda.is_available() or device >= torch.cuda.device_count():
    sys.exit(f'CUDA device {device} is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.')
print(f'GPU {device}: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}')
'@, $Device)

    & $python -c "import importlib.util; import sys; sys.exit(importlib.util.find_spec('ultralytics') is None)"
    if ($LASTEXITCODE -ne 0) {
        $requirements = 'experiments\requirements-yolo-rooms.txt'
        if ($uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue) {
            Invoke-Checked $uv.Source @('pip', 'install', '--python', $python, '-r', $requirements)
        }
        else {
            Invoke-Checked $python @('-m', 'pip', 'install', '-r', $requirements)
        }
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $run = Join-Path "output\yolo-rooms\$Split" $stamp
    $dataset = Join-Path $run 'data'
    $training = Join-Path $run 'train'
    $weights = Join-Path $training 'weights\best.pt'
    Write-Host "Run directory: $(Join-Path $PWD.Path $run)"

    Invoke-Checked $python @('-m', 'experiments.yolo_rooms', 'prepare', '--split', $Split, '--out', $dataset,
        '--imgsz', $ImageSize)
    Invoke-Checked $python @('-m', 'experiments.yolo_rooms', 'train', '--dataset', $dataset, '--out', $training,
        '--device', $Device, '--epochs', $Epochs, '--batch', $Batch, '--workers', $Workers, '--model', $Model)
    if ($Evaluate) {
        Invoke-Checked $python @('-m', 'experiments.yolo_rooms', 'evaluate', '--dataset', $dataset,
            '--weights', $weights, '--out', (Join-Path $run 'test'), '--device', $Device)
    }
    Write-Host "Best checkpoint: $(Join-Path $PWD.Path $weights)"
}
finally {
    Pop-Location
}
