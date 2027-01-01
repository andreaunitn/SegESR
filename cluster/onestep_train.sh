#!/bin/bash
#SBATCH --job-name=onestep_train
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Binary FreqOrtho-SR: training of the one-step model with 1-bit weights in the UNet (train.py), one-step environment
# (cluster/setup_onestep.sh, which also fetches the FreqOrtho-SR weights).
# Settings (environment variables):
#   RUN         run name (required): outputs in preset/train_output/binary/$RUN
#   TRAIN_ARGS  flags of train.py, e.g. "--keep_fp attn2 up1", "--lambda_lpips 1", "--max_steps 100 --val_every 50"
#   STOP_AFTER  minutes after which the run saves its state and stops (default 1380, 1 h before the 1-day limit)
#   EVAL        1: once finished, submit cluster/onestep_baselines.sh for the last checkpoint (default 0), scored as
#               binary_<RUN><EVAL_SUFFIX> (EVAL_SUFFIX default empty, e.g. _last30k)
#   MAX_SEGMENTS  most jobs in a chain (default 4)
#   TRAIN_ENV   adcsr: run train.py in ~/venvs/repro_adcsr_train (cluster/binary/setup_adcsr.sh), for --base adcsr;
#               tinysr: ~/venvs/repro_tinysr_train (cluster/binary/setup_tinysr.sh), for --base tinysr;
#               default: the one-step environment
# A run stopped by STOP_AFTER resubmits this script with the same settings and resumes from its state. It refuses to
# resume when the training code (train.py, segesr/) differs from that of the revision it started with (code_rev in the
# run folder); other changes (roadmap, dashboard, other scripts) do not stop it.
# (SegESR on FreqOrtho-SR, the SAM 2 branches, used this script with its own train.py: archive/freqortho_sam/.)
#
# Usage (from the repository root):
#   RUN=w1 EVAL=1 sbatch --comment="code:<rev> run:w1" cluster/onestep_train.sh
#   RUN=w1_keep TRAIN_ARGS="--keep_fp attn2" sbatch cluster/onestep_train.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

: "${RUN:?set RUN}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
SEGMENT="${SEGMENT:-1}"
MAX_SEGMENTS="${MAX_SEGMENTS:-4}"
OUT="preset/train_output/binary/$RUN"
mkdir -p "$OUT"

rev="$(git rev-parse --short HEAD)"
if [ -f "$OUT/code_rev" ] && ! git diff --quiet "$(cat "$OUT/code_rev")" HEAD -- train.py segesr; then
    echo "The run started with code $(cat "$OUT/code_rev"); train.py or segesr/ changed since (now $rev): not resuming."
    echo "Restore that revision, or remove $OUT/code_rev to resume with the new code on purpose."
    exit 1
fi
[ -f "$OUT/code_rev" ] || echo "$rev" > "$OUT/code_rev"
echo "Run $RUN ($TRAIN_ARGS), segment $SEGMENT/$MAX_SEGMENTS, code $rev, node $(hostname)"

case "${TRAIN_ENV:-onestep}" in
    onestep) run_train() { in_onestep "$@"; } ;;
    adcsr) source reproduce/common.sh; run_train() { in_repro adcsr_train "$@"; } ;;
    tinysr) source reproduce/common.sh; run_train() { in_repro tinysr_train "$@"; } ;;
    *) echo "Unknown TRAIN_ENV: $TRAIN_ENV"; exit 1 ;;
esac
# shellcheck disable=SC2086  # TRAIN_ARGS holds several flags
run_train python train.py --output_dir "$OUT" --stop_after_minutes "${STOP_AFTER:-1380}" $TRAIN_ARGS

if [ -f "$OUT/FINISHED" ]; then
    last="$(ls -v "$OUT"/checkpoints/binary_*.pt | tail -n 1)"
    echo "Finished; last checkpoint $last"
    if [ "${EVAL:-0}" = 1 ]; then
        sbatch --comment="code:$rev" --export=ALL,MODELS="binary_$RUN${EVAL_SUFFIX:-}=$last" cluster/onestep_baselines.sh
    fi
elif [ "$SEGMENT" -lt "$MAX_SEGMENTS" ]; then
    export RUN TRAIN_ARGS TRAIN_ENV   # through the environment: TRAIN_ARGS may hold commas, which --export would split
    SEGMENT="$((SEGMENT + 1))" sbatch --comment="code:$rev run:$RUN" --job-name="$SLURM_JOB_NAME" --export=ALL \
        cluster/onestep_train.sh
else
    echo "Not finished after $MAX_SEGMENTS jobs: not resubmitting."
    exit 1
fi
