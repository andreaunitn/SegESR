#!/bin/bash
#SBATCH --job-name=binary_auto
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cheap test of the automatic mixed precision, without training (roadmap: binary-auto; binary/auto_precision.py):
# probe of every layer at 1 bit, plans under budgets relative to mix_hr, and their step-0 quality on the validation
# images, for FreqOrtho-SR and OSEDiff; then the greedy plan measured in context (second test, reuses the probe) and
# the same greedy with the LPIPS of the decoded images as the measure (third test), then the report with the rules.
# Settings: OUT, results folder (default preset/train_output/binary_auto).
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:binary_auto" cluster/binary/auto_precision.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

OUT="${OUT:-preset/train_output/binary_auto}"
echo "Automatic precision, code $(git rev-parse --short HEAD), node $(hostname), results in $OUT"
mkdir -p "$OUT"
for base in freqortho osediff; do
    [ -f "$OUT/check_$base.json" ] || in_onestep python binary/auto_precision.py run --base "$base" --out "$OUT"
    [ -f "$OUT/check_greedy_$base.json" ] || in_onestep python binary/auto_precision.py greedy --base "$base" --out "$OUT"
    [ -f "$OUT/check_greedy_lpips_$base.json" ] || in_onestep python binary/auto_precision.py greedy --base "$base" --criterion lpips --out "$OUT"
done
in_onestep python binary/auto_precision.py report --out "$OUT" | tee "$OUT/report.txt"
