#!/bin/bash
#SBATCH --job-name=view_oracle_probe
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Oracle test of a learned fusion of the 8 FreqOrtho views (roadmap: view-fusion), CPU only:
# view_oracle_probe.py on preset/datasets/reliability_eval -> preset/train_output/view_fusion/oracle.json.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:oracle" cluster/view_oracle_probe.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
echo "Run oracle, code $(git rev-parse --short HEAD), node $(hostname)"
in_container python view_oracle_probe.py --data_root preset/datasets/reliability_eval \
    --out preset/train_output/view_fusion/oracle.json
