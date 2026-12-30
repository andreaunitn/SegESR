#!/bin/bash
#SBATCH --job-name=binary_base_check
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cheap test of OSEDiff as base of the binary recipe, without training (roadmap: binary-osediff;
# binary/quick_tests/base_check.py): one group at a time at 1 bit on FreqOrtho-SR and OSEDiff, then the full-precision
# OSEDiff of test.py against passionsr_fp on 20 RealSR images (twice, for the sampling floor), then the report.
# Needs preset/external/OSEDiff and preset/models/osediff/osediff.pkl (copied back from preset/archive).
# Settings: OUT, results folder (default preset/train_output/binary_osediff/check).
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:osediff_check" cluster/binary/base_check.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

OUT="${OUT:-preset/train_output/binary_osediff/check}"
echo "Base check, code $(git rev-parse --short HEAD), node $(hostname), results in $OUT"
mkdir -p "$OUT"
for base in freqortho osediff; do
    [ -f "$OUT/groups_$base.json" ] || in_onestep python binary/quick_tests/base_check.py groups --base "$base" --out "$OUT"
done

data_dir=preset/datasets/test_datasets/RealSR
subset="$OUT/lr_subset"
mkdir -p "$subset"
find "$data_dir/test_LR" -maxdepth 1 -name "*.png" | sort | head -20 | while read -r f; do ln -sf "$PWD/$f" "$subset/"; done
for run in a b; do
    if [ ! -d "$OUT/fp_$run/sample00" ]; then
        in_onestep python test.py --checkpoint none --base osediff -i "$subset" -o "$OUT/fp_$run/raw"
        in_container python data_tools/collect_sr.py --src_dir "$OUT/fp_$run/raw" --lr_dir "$subset" --output_dir "$OUT/fp_$run"
    fi
done
in_onestep python binary/quick_tests/base_check.py compare --ours "$OUT/fp_a/sample00" --again "$OUT/fp_b/sample00" \
    --ref preset/datasets/output/passionsr_fp/RealSR/sample00 --out "$OUT"
in_onestep python binary/quick_tests/base_check.py report --out "$OUT" | tee "$OUT/report.txt"
