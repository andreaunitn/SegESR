#!/bin/bash
#SBATCH --job-name=binary_speed
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --exclusive
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Real speed on CPU, cheap test (roadmap: binary-speed; binary/cpu_speed.py): fp32 times of FreqOrtho-SR on one
# 512 x 512 image, then every distinct layer alone in fp32, INT8 (PyTorch) and with our W1A8 kernels, at 16 threads
# (one socket) and at 1 thread; then the whole model timed with the layers really replaced (e2e: fp32, INT8
# everywhere, ours); then the report. A whole node, so that nothing else runs beside it. Steps already done are skipped.
# Settings: OUT, results folder (default preset/train_output/binary_speed); THREADS (default "16 1").
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:binary_speed" cluster/binary/cpu_speed.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

OUT="${OUT:-preset/train_output/binary_speed}"
THREADS="${THREADS:-16 1}"
export OMP_PLACES=cores OMP_PROC_BIND=close
echo "CPU speed, code $(git rev-parse --short HEAD), node $(hostname), results in $OUT"
lscpu | grep -E "Model name|Socket|Core|Thread|L2|L3|Flags" | cut -c1-200
mkdir -p "$OUT"
for t in $THREADS; do
    [ -f "$OUT/pipeline_$t.json" ] || OMP_NUM_THREADS=$t in_onestep python binary/cpu_speed.py pipeline --threads "$t" --out "$OUT"
    [ -f "$OUT/layers_$t.json" ] || OMP_NUM_THREADS=$t in_onestep python binary/cpu_speed.py layers --threads "$t" \
        --specs "$OUT/pipeline_$t.json" --out "$OUT"
    [ -f "$OUT/e2e_$t.json" ] || OMP_NUM_THREADS=$t in_onestep python binary/cpu_speed.py e2e --threads "$t" --out "$OUT"
done
in_onestep python binary/cpu_speed.py report --out "$OUT" | tee "$OUT/report.txt"
