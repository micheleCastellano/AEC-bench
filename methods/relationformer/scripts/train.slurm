#!/bin/bash
#SBATCH --job-name=rf-train
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Training on one node with all its GPUs (torchrun, DistributedDataParallel).
#
# Submit from the repository root:
#   EXP=aec-a40 sbatch -p gpu_a40 --exclude=compute-5-11 methods/relationformer/scripts/train.slurm
#   EXP=run1 BATCH=10 EXTRA="--amp bf16" sbatch methods/relationformer/scripts/train.slurm
#
# BATCH is per GPU (1024x1024 plans: default 4). If the job is resubmitted with the same EXP,
# training resumes from trained_weights/relationformer/runs/$EXP/last.pt.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
mkdir -p logs
METHOD=relationformer source scripts/cluster_env.sh

EXP=${EXP:?set EXP=<experiment name>}
METHOD_DIR=methods/relationformer
CONFIG=${CONFIG:-$METHOD_DIR/configs/relationformer.yaml}
BATCH=${BATCH:-4}
EXTRA=${EXTRA:-}
NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} / NGPU ))

RESUME=""
LAST="trained_weights/relationformer/runs/$EXP/last.pt"
[ -f "$LAST" ] && RESUME="--resume $LAST"

# requeue the job shortly before the time limit (training resumes from last.pt)
trap 'echo "time limit reached: requeue"; scontrol requeue "$SLURM_JOB_ID"' USR1

"$ENV_DIR/bin/python" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" -m methods.relationformer.train \
    --config "$CONFIG" --exp-name "$EXP" -b "$BATCH" --workers "$WORKERS" $RESUME $EXTRA &
wait
