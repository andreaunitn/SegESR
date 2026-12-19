#!/bin/bash
#SBATCH --job-name=binary_act
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Activations at 8 and 4 bits on a trained binary FreqOrtho-SR, without training (binary_act_quant.py).
# Settings (environment variables): RUN, the run of train.py (default mix_hr).
# Results in preset/train_output/binary_act/<RUN>/results.json.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:act_mix_hr" cluster/binary_act_quant.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-mix_hr}"
echo "Run $RUN, code $(git rev-parse --short HEAD), node $(hostname)"
in_onestep python binary_act_quant.py --run "preset/train_output/binary/$RUN" --out "preset/train_output/binary_act/$RUN"
