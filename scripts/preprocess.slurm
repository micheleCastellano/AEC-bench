#!/bin/bash
#SBATCH --job-name=aec-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# CPU job: data/all-images + data/graphml -> letterboxed plans + train/val/test split.
#   sbatch scripts/preprocess.slurm [out_dir] [extra aec2graph-preprocess options]
#   e.g. grouped classes:
#   sbatch scripts/preprocess.slurm ./data/aec_graphs_grouped --class-map configs/classes/grouped.yaml
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
source scripts/cluster_env.sh

OUT=${1:-./data/aec_graphs}
python -m aec2graph.preprocess --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}" "${@:2}"
