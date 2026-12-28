#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash experiments/train_yolo_rooms.sh [options]

Options:
  --split VALUE       current or by-verification (default: by-verification)
  --epochs NUMBER     Training epochs (default: 100)
  --batch NUMBER      Batch size (default: 2)
  --imgsz NUMBER      Image size, multiple of 32 (default: 1024)
  --workers NUMBER    Data loader workers (default: 0)
  --device NUMBER     CUDA device index (default: 0)
  --model VALUE       Ultralytics model or weights path (default: yolo11s.pt)
  --evaluate          Evaluate the test split after training
  -h, --help          Show this help
EOF
}

fail() {
    echo "Error: $*" >&2
    exit 1
}

is_integer_in_range() {
    local value=$1 min=$2 max=$3
    [[ $value =~ ^[0-9]+$ && ${#value} -le 5 ]] || return 1
    value=$((10#$value))
    (( value >= min && value <= max ))
}

split=by-verification
epochs=100
batch=2
imgsz=1024
workers=0
device=0
model=yolo11s.pt
evaluate=false

while (($#)); do
    case $1 in
        --split)
            (($# >= 2)) || fail "--split requires a value"
            split=$2
            shift 2
            ;;
        --epochs)
            (($# >= 2)) || fail "--epochs requires a value"
            epochs=$2
            shift 2
            ;;
        --batch)
            (($# >= 2)) || fail "--batch requires a value"
            batch=$2
            shift 2
            ;;
        --imgsz)
            (($# >= 2)) || fail "--imgsz requires a value"
            imgsz=$2
            shift 2
            ;;
        --workers)
            (($# >= 2)) || fail "--workers requires a value"
            workers=$2
            shift 2
            ;;
        --device)
            (($# >= 2)) || fail "--device requires a value"
            device=$2
            shift 2
            ;;
        --model)
            (($# >= 2)) || fail "--model requires a value"
            model=$2
            shift 2
            ;;
        --evaluate)
            evaluate=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail "unknown option: $1 (use --help for usage)"
            ;;
    esac
done

case $split in
    current|by-verification) ;;
    *) fail "--split must be 'current' or 'by-verification'" ;;
esac
is_integer_in_range "$epochs" 1 10000 || fail "--epochs must be between 1 and 10000"
is_integer_in_range "$batch" 1 1024 || fail "--batch must be between 1 and 1024"
is_integer_in_range "$imgsz" 32 8192 || fail "--imgsz must be between 32 and 8192"
(( 10#$imgsz % 32 == 0 )) || fail "--imgsz must be a multiple of 32"
is_integer_in_range "$workers" 0 64 || fail "--workers must be between 0 and 64"
is_integer_in_range "$device" 0 63 || fail "--device must be between 0 and 63"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python="$PWD/.venv/bin/python"
if [[ ! -x $python ]]; then
    fail "Missing $python. Set up the project's .venv with CUDA-enabled PyTorch and torchvision first."
fi

"$python" - "$device" <<'PY'
import sys
import torch
import torchvision

device = int(sys.argv[1])
if not torch.cuda.is_available() or device >= torch.cuda.device_count():
    sys.exit(f"CUDA device {device} is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.")
print(f"GPU {device}: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}")
PY

if ! "$python" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('ultralytics') is None)"; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$python" -r experiments/requirements-yolo-rooms.txt
    else
        "$python" -m pip install -r experiments/requirements-yolo-rooms.txt
    fi
fi

if ! "$python" -c 'import cv2' >/dev/null 2>&1; then
    echo "OpenCV cannot load its GUI-linked build; switching to headless OpenCV."
    if "$python" -c 'from importlib.metadata import distribution; distribution("opencv-python")' >/dev/null 2>&1; then
        if command -v uv >/dev/null 2>&1; then
            uv pip uninstall --python "$python" opencv-python
        else
            "$python" -m pip uninstall -y opencv-python
        fi
    fi
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$python" opencv-python-headless
    else
        "$python" -m pip install opencv-python-headless
    fi
fi
"$python" -c 'import cv2; from ultralytics import YOLO'

stamp=$(date +%Y%m%d-%H%M%S-%3N)
run="output/yolo-rooms/$split/$stamp"
dataset="$run/data"
training="$run/train"
weights="$training/weights/best.pt"
echo "Run directory: $PWD/$run"

"$python" -m experiments.yolo_rooms prepare \
    --split "$split" --out "$dataset" --imgsz "$imgsz"
"$python" -m experiments.yolo_rooms train \
    --dataset "$dataset" --out "$training" \
    --device "$device" --epochs "$epochs" --batch "$batch" \
    --workers "$workers" --model "$model"
if [[ $evaluate == true ]]; then
    "$python" -m experiments.yolo_rooms evaluate \
        --dataset "$dataset" --weights "$weights" \
        --out "$run/test" --device "$device"
fi
echo "Best checkpoint: $PWD/$weights"
