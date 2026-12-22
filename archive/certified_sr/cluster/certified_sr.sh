#!/bin/bash
#SBATCH --job-name=certified_sr
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cheap test of certified SR (roadmap: cert-sr): certified_sr.py on RealSR and DRealSR, one-step environment (lpips).
# Inputs: preset/datasets/reliability_eval/<dataset>/{sr,hr,esrnet,pisasr,osediff,fidesr,seesr,tta1..tta7}
# (the images of the conformal tests) and the v0 maps in preset/train_output/reliability_head/v0/eval_best.
# Results: preset/train_output/certified_sr/$RUN/results.json and examples/.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:test" cluster/certified_sr.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-test}"
echo "Run $RUN, code $(git rev-parse --short HEAD), node $(hostname)"
in_onestep python certified_sr.py --data_root preset/datasets/reliability_eval \
    --maps preset/train_output/reliability_head/v0/eval_best --out "preset/train_output/certified_sr/$RUN"
