#!/bin/bash
#SBATCH --job-name=reliability_data
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Training data of the reliability maps (docs/reliability_maps_plan.md):
#   1. FreqOrtho-SR on the LR images of LSDIR, with the same script and settings as its evaluation
#      (cluster/onestep_baselines.sh: test_pisasr.py, default one-step mode, process size 512, x4) -> LSDIR/sr_freqortho;
#   2. the targets per 16x16 window (data_tools/reliability_targets.py) -> LSDIR/reliability.
# Resumable: only the LR images without an output are generated, existing targets are skipped.
#
# Usage (from the repository root):
#   sbatch cluster/reliability_data.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

ROOT="$PWD"
D="preset/datasets/train_datasets/LSDIR"
SR="$D/sr_freqortho"
mkdir -p "$SR"

# test_pisasr.py processes a whole folder and does not skip existing outputs: give it only the missing ones
todo="$(mktemp -d)"
trap 'rm -rf "$todo"' EXIT
for f in "$D"/lr/*.png; do
    [ -f "$SR/$(basename "$f")" ] || ln -s "$ROOT/$f" "$todo/"
done
n_todo=$(find "$todo" -maxdepth 1 -name "*.png" | wc -l)
echo "LR images: $(find "$D/lr" -maxdepth 1 -name "*.png" | wc -l), still to generate: $n_todo"

if [ "$n_todo" -gt 0 ]; then
    in_onestep bash -c 'cd "$0" && exec python test_pisasr.py "$@"' "$ROOT/preset/external/FreqOrtho-SR" \
        --pretrained_model_path "$ROOT/preset/models/stable-diffusion-2-1-base" \
        --pretrained_path "$ROOT/preset/models/freqortho/freqortho_sr.pkl" \
        --process_size 512 --upscale 4 --default \
        --input_image "$todo" --output_dir "$ROOT/$SR" | { grep -v "^Inference time" || true; }   # one line per image
fi

n_lr=$(find "$D/lr" -maxdepth 1 -name "*.png" | wc -l)
n_sr=$(find "$SR" -maxdepth 1 -name "*.png" | wc -l)
if [ "$n_sr" -ne "$n_lr" ]; then
    echo "Only $n_sr outputs for $n_lr LR images: not computing the targets."
    exit 1
fi

in_container python data_tools/reliability_targets.py --sr_dir "$SR" --gt_dir "$D/gt" \
    --out_dir "$D/reliability" --skip_existing
