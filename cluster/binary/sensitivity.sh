#!/bin/bash
#SBATCH --job-name=binary_sens
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-14%8
#SBATCH --output=slurm_logs/%x_%A_%a.log
#
# Sensitivity of FreqOrtho-SR to 1-bit weights (roadmap: binary-sens): one array task per configuration of
# binary/quick_tests/sensitivity.py (fp, the 9 position groups, the 4 type groups, all), each binarizing one group of the UNet,
# retraining it briefly against the full-precision model and measuring it on RealSR and DRealSR (one-step environment),
# then MUSIQ and CLIPIQA of its outputs (SegESR environment). Outputs in preset/train_output/binary_sens/<config>.
# Then: python3 binary/quick_tests/sensitivity.py report (summary and kill rule).
# Settings (environment variables): RUN_ARGS, extra flags of `binary/quick_tests/sensitivity.py run` (e.g. "--steps 20").
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:binary_sens" cluster/binary/sensitivity.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

configs=(fp down0 down1 down2 down3 mid up0 up1 up2 up3 res attn1 attn2 ff all)
config="${configs[$SLURM_ARRAY_TASK_ID]}"
echo "Config $config, code $(git rev-parse --short HEAD), node $(hostname)"

# shellcheck disable=SC2086  # RUN_ARGS holds several flags
in_onestep python binary/quick_tests/sensitivity.py run --config "$config" ${RUN_ARGS:-}
in_container python binary/quick_tests/sensitivity.py noref --config "$config"
