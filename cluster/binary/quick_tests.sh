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
#   TEST  act (default): activations at 8 and 4 bits (binary/quick_tests/act_quant.py);
#         hr: weights and activations of the blocks kept in fp16 at 8 and 4 bits (binary/quick_tests/hr_quant.py);
#         ideas: sparse/low-rank branches, rotation for 4-bit inputs, VAE at 8 bits (binary/quick_tests/ideas.py);
#         the sensitivity test has its own script (cluster/binary/sensitivity.sh)
#   RUN   the run of train.py (default mix_hr)
#   OUT   results folder (default preset/train_output/binary_<TEST>/<RUN>), results.json inside
#   ARGS  more arguments of the script (e.g. ARGS="--tests vae8" with TEST=ideas)
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:act_mix_hr" cluster/binary/quick_tests.sh
#   TEST=hr sbatch --comment="code:<rev> run:hr_mix_hr" cluster/binary/quick_tests.sh
#   TEST=ideas sbatch --comment="code:<rev> run:ideas_mix_hr" cluster/binary/quick_tests.sh
#   TEST=ideas ARGS="--tests vae8" OUT=preset/train_output/binary_ideas/mix_hr_vae sbatch --comment=... cluster/binary/quick_tests.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

TEST="${TEST:-act}"
RUN="${RUN:-mix_hr}"
case "$TEST" in act) script=act_quant ;; hr) script=hr_quant ;; ideas) script=ideas ;; *) echo "unknown TEST: $TEST" >&2; exit 1 ;; esac
echo "Test $TEST, run $RUN, code $(git rev-parse --short HEAD), node $(hostname)"
OUT="${OUT:-preset/train_output/binary_$TEST/$RUN}"
echo "Results in $OUT, extra arguments: ${ARGS:-none}"
# shellcheck disable=SC2086  # ARGS holds several arguments
in_onestep python "binary/quick_tests/$script.py" --run "preset/train_output/binary/$RUN" --out "$OUT" ${ARGS:-}
