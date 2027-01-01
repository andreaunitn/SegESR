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
# Low-bit checkpoints of a trained binary FreqOrtho-SR, OSEDiff or AdcSR (base of the run), without training (binary/make_lowbit.py), their size and operations
# (data_tools/efficiency.py) and, on request, the jobs that use them.
# Settings (environment variables):
#   RUN    the run of train.py (default mix_hr)
#   CONFIGS  configurations to write (default "w8a8 w4a8 w4a8b4"; w4a4r: rotation for 4-bit inputs, VAE at 8 bits)
#   OUT    folder of the checkpoints (default preset/train_output/binary_lowbit/<RUN>; another one keeps those written)
#   EVAL   configurations to evaluate with cluster/onestep_baselines.sh, e.g. "w8a8" (default: none);
#          scored as binary_<RUN>_<configuration>
#   TRAIN  a configuration to train with cluster/onestep_train.sh, as run <RUN>_<configuration> (default: none)
#   TRAIN_STEPS  its steps (default 10000)
# Results in <OUT>/.
#
# Usage (from the repository root):
#   EVAL=w8a8 TRAIN=w4a8 sbatch --comment="code:<rev> run:lowbit_mix_hr" cluster/binary/make_lowbit.sh
#   CONFIGS=w4a4r OUT=preset/train_output/binary_lowbit/mix_hr_rot sbatch --comment="code:<rev> run:lowbit_mix_hr_rot" cluster/binary/make_lowbit.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-mix_hr}"
OUT="${OUT:-preset/train_output/binary_lowbit/$RUN}"
CONFIGS="${CONFIGS:-w8a8 w4a8 w4a8b4}"
read -r -a configs <<< "$CONFIGS"
rev="$(git rev-parse --short HEAD)"
read -r -a evals <<< "${EVAL:-}"
echo "Low-bit checkpoints of $RUN, code $rev, node $(hostname)"
for config in "${configs[@]}"; do
    case "$config" in w8a8|w4a8|w4a8b4|w4a4r) ;; *) echo "unknown configuration: $config" >&2; exit 1 ;; esac
done
for config in "${evals[@]}" ${TRAIN:-}; do
    [[ " ${configs[*]} " == *" $config "* ]] || { echo "$config is not among CONFIGS ($CONFIGS)" >&2; exit 1; }
done

base="$(in_container python -c "import json, sys; print(json.load(open(sys.argv[1])).get('base', 'freqortho'))" \
    "preset/train_output/binary/$RUN/config.json" | tail -n 1)"
if [ "$base" = adcsr ]; then   # AdcSR needs a recent diffusers: its environment (cluster/binary/setup_adcsr.sh)
    source reproduce/common.sh
    in_repro adcsr_train python binary/make_lowbit.py --configs "$CONFIGS" --run "preset/train_output/binary/$RUN" --out "$OUT"
    # data_tools/efficiency.py counts SD 2.1 UNets: the costs of AdcSR come from cluster/measure_cost.sh
else
    in_onestep python binary/make_lowbit.py --configs "$CONFIGS" --run "preset/train_output/binary/$RUN" --out "$OUT"
    sizes=()
    for config in "${configs[@]}"; do sizes+=("binary_${RUN}_$config:$OUT/binary_$config.pt"); done
    in_onestep python data_tools/efficiency.py "${sizes[@]}"
fi

for config in "${evals[@]}"; do
    MODELS="binary_${RUN}_$config=$OUT/binary_$config.pt" sbatch --time=04:00:00 \
        --comment="code:$rev run:eval_${RUN}_$config" --export=ALL cluster/onestep_baselines.sh
done
if [ -n "${TRAIN:-}" ]; then
    [ "$base" = adcsr ] && export TRAIN_ENV=adcsr
    RUN="${RUN}_$TRAIN" EVAL=1 TRAIN_ARGS="--base $base --lowbit $OUT/binary_$TRAIN.pt --lambda_lpips 1 --lpips_crop 32 --max_steps ${TRAIN_STEPS:-10000}" \
        sbatch --comment="code:$rev run:${RUN}_$TRAIN" --export=ALL cluster/onestep_train.sh
fi
