#!/bin/bash
#SBATCH --job-name=rf-eval
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Evaluation of a checkpoint on the test split (metrics.json + predicted GraphML files).
# Submit from the repository root:
#   EXP=run1 sbatch -p gpu_a40 --exclude=compute-5-11 methods/relationformer/scripts/evaluate.slurm   # uses trained_weights/relationformer/runs/$EXP/best.pt
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
mkdir -p logs
METHOD=relationformer source scripts/cluster_env.sh

EXP=${EXP:?set EXP=<experiment name>}
CKPT=${CKPT:-trained_weights/relationformer/runs/$EXP/best.pt}
"$ENV_DIR/bin/python" -m methods.relationformer.evaluate --checkpoint "$CKPT" --split test --out "results/relationformer/$EXP" --save-graphs \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
