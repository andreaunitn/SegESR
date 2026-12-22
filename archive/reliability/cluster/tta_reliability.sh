#!/bin/bash
#SBATCH --job-name=tta_reliability
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Self-agreement of FreqOrtho-SR across the 8 flips and rotations of the LR (roadmap: rel-conformal, test 2):
# FreqOrtho on views 1..7 of RealSR and DRealSR (view 0 = the existing outputs in preset/datasets/output/freqortho),
# outputs turned back onto the original grid in preset/datasets/output/freqortho_tta/<dataset>/t<k>.
# Then, locally: conformal_reliability.py with the tta folders (score agree_tta). Resumable per view.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:tta" cluster/tta_reliability.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
echo "Run tta, code $(git rev-parse --short HEAD), node $(hostname)"

ROOT="$PWD"
MODELS_DIR="$ROOT/preset/models"
for ds in ${DATASETS:-RealSR DRealSR}; do
    lr="preset/datasets/test_datasets/$ds/test_LR"
    views="preset/datasets/tta_lr/$ds"
    out="preset/datasets/output/freqortho_tta/$ds"
    in_container python data_tools/tta_views.py make --lr_dir "$lr" --out_root "$views"
    n_lr=$(find "$lr" -maxdepth 1 -type f | wc -l)
    for k in 1 2 3 4 5 6 7; do
        if [ -d "$out/t$k" ] && [ "$(find "$out/t$k" -maxdepth 1 -name '*.png' | wc -l)" -eq "$n_lr" ]; then
            echo "## $ds view $k: already done"
            continue
        fi
        echo "## $ds view $k: generating"
        tmp="$out/_view$k"
        rm -rf "$tmp"
        mkdir -p "$tmp/raw"
        in_onestep bash -c 'cd "$0" && exec python test_pisasr.py "$@"' "$ROOT/preset/external/FreqOrtho-SR" \
            --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
            --pretrained_path "$MODELS_DIR/freqortho/freqortho_sr.pkl" \
            --process_size 512 --upscale 4 --default \
            --input_image "$ROOT/$views/t$k" --output_dir "$ROOT/$tmp/raw"
        in_container python data_tools/collect_sr.py --src_dir "$tmp/raw" --lr_dir "$views/t$k" --output_dir "$tmp"
        in_container python data_tools/tta_views.py invert --k "$k" --sr_dir "$tmp/sample00" --out_dir "$out/t$k"
        rm -rf "$tmp"
    done
done
du -sh preset/datasets/output/freqortho_tta preset/datasets/tta_lr
