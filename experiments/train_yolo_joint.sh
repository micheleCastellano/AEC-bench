#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash experiments/train_yolo_joint.sh [new-run-directory]'
    echo 'Optional environment overrides: EPOCHS (100), BATCH (8), WORKERS (4), DEVICE (0).'
    exit 0
fi
if (($# > 1)) || [[ ${1:-} == -* ]]; then
    echo 'Expected at most one run directory; use --help for usage.' >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run=${1:-output/yolo-joint/by-verification/$(date +%Y%m%d-%H%M%S-%3N)}
mkdir -p -- "$(dirname "$run")"
mkdir -- "$run"
device=${DEVICE:-0}
export YOLO_OFFLINE=true
python=("$PWD/.venv/bin/python" -u -m experiments.yolo_joint)

echo "Run directory: $run"
"${python[@]}" prepare --out "$run/data"
for attempt in 1 2 3; do
    training="$run/train-attempt-$attempt"
    echo "[$(date -Is)] joint: training attempt $attempt/3 ($training)"
    if "${python[@]}" train --dataset "$run/data" --out "$training" --device "$device" \
            --epochs "${EPOCHS:-100}" --batch "${BATCH:-8}" --workers "${WORKERS:-4}"; then
        "${python[@]}" evaluate --dataset "$run/data" --out "$run/test" --device "$device" \
            --joint-weights "$training/weights/best.pt"
        echo "[$(date -Is)] Complete: $run/test/metrics.json"
        exit 0
    else
        status=$?
    fi
    echo "[$(date -Is)] joint: attempt $attempt failed (exit $status)." >&2
    if ((attempt < 3)); then
        sleep 5
    fi
done
echo 'No successful training after 3 attempts; stopping.' >&2
exit "$status"
