#!/bin/bash
#SBATCH --job-name=binary_tinysr_check
#SBATCH --partition=department_only
#SBATCH --exclude=node112,node125
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cheap test of TinySR as base of the binary recipe (roadmap: binary-tinysr; binary/quick_tests/tinysr_check.py):
# reproduction of the official outputs, one group at a time at 1 bit (picks the KEEP blocks to keep in full precision),
# 2000 steps of train.py with those blocks in full precision (settings of the short test of binary-adcsr), the W8A8 of
# binary/make_lowbit.py on step 2000, then the report with the rules. Environment ~/venvs/repro_tinysr_train
# (cluster/binary/setup_tinysr.sh). Each stage is skipped when its output exists.
# Settings: OUT, results folder (default preset/train_output/binary_tinysr/check); RUN, the short training (default
# tinysr_keep2_2k, in preset/train_output/binary/).
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:tinysr_check" cluster/binary/tinysr_check.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
source reproduce/common.sh

OUT="${OUT:-preset/train_output/binary_tinysr/check}"
RUN="${RUN:-tinysr_keep2_2k}"
run_dir="preset/train_output/binary/$RUN"
lowbit="preset/train_output/binary_lowbit/$RUN"
echo "TinySR check, code $(git rev-parse --short HEAD), node $(hostname), results in $OUT"
mkdir -p "$OUT"
py() { in_repro tinysr_train python "$@"; }
[ -f "$OUT/reproduce.json" ] || py binary/quick_tests/tinysr_check.py reproduce --out "$OUT"
[ -f "$OUT/keep.txt" ] || py binary/quick_tests/tinysr_check.py groups --out "$OUT"
read -r -a keep < "$OUT/keep.txt"
if [ ! -f "$run_dir/FINISHED" ]; then
    mkdir -p "$run_dir"
    [ -f "$run_dir/code_rev" ] || git rev-parse --short HEAD > "$run_dir/code_rev"
    py train.py --base tinysr --keep_fp "${keep[@]}" --max_steps 2000 --val_every 1000 --save_every 2000 \
        --lr 5e-5 --warmup_steps 500 --lambda_lpips 1 --lpips_crop 32 --output_dir "$run_dir"
fi
[ -f "$lowbit/results.json" ] || py binary/make_lowbit.py --configs w8a8 --run "$run_dir" --step 2000 --out "$lowbit"
py binary/quick_tests/tinysr_check.py report --out "$OUT" --run "$run_dir" --lowbit "$lowbit" | tee "$OUT/report.txt"
