#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash experiments/train_yolo_items.sh [new-run-directory]'
    echo 'Optional environment overrides: EPOCHS (100), BATCH (8), WORKERS (4), DEVICE (0).'
    exit 0
fi
if (($# > 1)) || [[ ${1:-} == -* ]]; then
    echo 'Expected at most one run directory; use --help for usage.' >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python="$PWD/.venv/bin/python"
if [[ ! -x $python ]]; then
    echo "Missing executable: $python" >&2
    exit 1
fi

run=${1:-output/yolo-items/by-verification/$(date +%Y%m%d-%H%M%S-%3N)}
mkdir -p -- "$(dirname "$run")"
mkdir -- "$run"
run=$(cd "$run" && pwd -P)
dataset="$run/data"
device=${DEVICE:-0}
export YOLO_OFFLINE=true
echo "Run directory: $run"

"$python" -u -m experiments.yolo_items prepare --out "$dataset"

train_mode() {
    local mode=$1 attempt dir status
    for attempt in 1 2 3; do
        dir="$run/train-$mode-attempt-$attempt"
        echo "[$(date -Is)] $mode: training attempt $attempt/3 ($dir)"
        if "$python" -u -m experiments.yolo_items train --mode "$mode" --dataset "$dataset" --out "$dir" \
                --epochs "${EPOCHS:-100}" --batch "${BATCH:-8}" --workers "${WORKERS:-4}" --device "$device"; then
            printf '%s\n' "$dir/weights/best.pt" > "$run/$mode-best.txt"
            return 0
        else
            status=$?
        fi
        echo "[$(date -Is)] $mode: attempt $attempt failed (exit $status)." >&2
        if ((attempt < 3)); then
            sleep 5
        fi
    done
    echo "$mode: no successful training after 3 attempts; stopping." >&2
    return "$status"
}

train_mode full
train_mode crops
"$python" -u -m experiments.yolo_items evaluate --dataset "$dataset" --out "$run/test" --device "$device" \
    --full-weights "$(< "$run/full-best.txt")" --crops-weights "$(< "$run/crops-best.txt")"
echo "[$(date -Is)] Complete: $run/test/metrics.json"
