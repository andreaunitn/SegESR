#!/bin/bash
#SBATCH --job-name=reliability_head
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Training of the reliability head v0 on LSDIR (train_reliability.py), then its evaluation on RealSR, DRealSR and
# DIV2K -> preset/train_output/reliability_head/$RUN/eval_best/results.json. Needs cluster/reliability_data.sh first.
# Resubmitting with the same RUN resumes from last.pt.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:v0" cluster/reliability_head.sh
#   RUN=v0b TRAIN_ARGS="--rho_weight 0.5" sbatch cluster/reliability_head.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-v0}"
echo "Run $RUN (${TRAIN_ARGS:-}), code $(git rev-parse --short HEAD), node $(hostname)"
in_container python train_reliability.py --run "$RUN" --workers "${SLURM_CPUS_PER_TASK:-8}" ${TRAIN_ARGS:-}
