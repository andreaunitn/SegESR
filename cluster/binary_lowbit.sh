#!/bin/bash
#SBATCH --job-name=binary_lowbit
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Low-bit checkpoints of a trained binary FreqOrtho-SR, without training (binary_lowbit.py), their size and operations
# (data_tools/efficiency.py) and, on request, the jobs that use them.
# Settings (environment variables):
#   RUN    the run of train.py (default mix_hr)
#   EVAL   configurations to evaluate with cluster/onestep_baselines.sh, e.g. "w8a8" (default: none);
#          scored as binary_<RUN>_<configuration>
#   TRAIN  a configuration to train with cluster/onestep_train.sh, as run <RUN>_<configuration> (default: none)
#   TRAIN_STEPS  its steps (default 10000)
# Results in preset/train_output/binary_lowbit/<RUN>/.
#
# Usage (from the repository root):
#   EVAL=w8a8 TRAIN=w4a8 sbatch --comment="code:<rev> run:lowbit_mix_hr" cluster/binary_lowbit.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-mix_hr}"
OUT="preset/train_output/binary_lowbit/$RUN"
rev="$(git rev-parse --short HEAD)"
read -r -a evals <<< "${EVAL:-}"
echo "Low-bit checkpoints of $RUN, code $rev, node $(hostname)"
for config in "${evals[@]}" ${TRAIN:-}; do
    case "$config" in w8a8|w4a8|w4a8b4) ;; *) echo "unknown configuration: $config" >&2; exit 1 ;; esac
done

in_onestep python binary_lowbit.py --run "preset/train_output/binary/$RUN" --out "$OUT"
in_onestep python data_tools/efficiency.py \
    "binary_${RUN}_w8a8:$OUT/binary_w8a8.pt" "binary_${RUN}_w4a8:$OUT/binary_w4a8.pt"

for config in "${evals[@]}"; do
    MODELS="binary_${RUN}_$config=$OUT/binary_$config.pt" sbatch --time=04:00:00 \
        --comment="code:$rev run:eval_${RUN}_$config" --export=ALL cluster/onestep_baselines.sh
done
if [ -n "${TRAIN:-}" ]; then
    RUN="${RUN}_$TRAIN" EVAL=1 TRAIN_ARGS="--lowbit $OUT/binary_$TRAIN.pt --lambda_lpips 1 --lpips_crop 32 --max_steps ${TRAIN_STEPS:-10000}" \
        sbatch --comment="code:$rev run:${RUN}_$TRAIN" --export=ALL cluster/onestep_train.sh
fi
