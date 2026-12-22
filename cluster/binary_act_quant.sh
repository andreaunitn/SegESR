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
# Low-bit tests on a trained binary FreqOrtho-SR, without training.
# Settings (environment variables):
#   TEST  act (default): activations at 8 and 4 bits (binary_act_quant.py);
#         hr: weights and activations of the blocks kept in fp16 at 8 and 4 bits (binary_hr_quant.py);
#         ideas: sparse/low-rank branches, rotation for 4-bit inputs, VAE at 8 bits (binary_ideas_quant.py)
#   RUN   the run of train.py (default mix_hr)
# Results in preset/train_output/binary_<TEST>/<RUN>/results.json.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:act_mix_hr" cluster/binary_act_quant.sh
#   TEST=hr sbatch --comment="code:<rev> run:hr_mix_hr" cluster/binary_act_quant.sh
#   TEST=ideas sbatch --comment="code:<rev> run:ideas_mix_hr" cluster/binary_act_quant.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

TEST="${TEST:-act}"
RUN="${RUN:-mix_hr}"
case "$TEST" in act|hr|ideas) ;; *) echo "unknown TEST: $TEST" >&2; exit 1 ;; esac
echo "Test $TEST, run $RUN, code $(git rev-parse --short HEAD), node $(hostname)"
in_onestep python "binary_${TEST}_quant.py" --run "preset/train_output/binary/$RUN" --out "preset/train_output/binary_$TEST/$RUN"
