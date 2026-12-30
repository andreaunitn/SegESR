#!/bin/bash
#SBATCH --job-name=view_mean_metrics
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cheap test of the self-ensemble of FreqOrtho (roadmap: view-mean): the pixel mean of its 8 flip/rotation views
# had lower LPIPS, higher PSNR and less invented detail than its output (certified_sr.py). Does it keep the
# no-reference quality (MUSIQ, MANIQA, CLIPIQA, NIQE) that real-world SR is judged on?
# 1. mean of preset/datasets/reliability_eval/<dataset>/{sr,tta1..tta7} -> .../<dataset>/view_mean;
# 2. data_tools/metrics.py (full-reference and no-reference) on sr, view_mean and the other models of the folder
#    -> preset/train_output/view_mean/metrics/<dataset>/results_<model>.json.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:test" cluster/view_mean_metrics.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
echo "Run view_mean, code $(git rev-parse --short HEAD), node $(hostname)"

OUT=preset/train_output/view_mean/metrics
for ds in RealSR DRealSR; do
    d="preset/datasets/reliability_eval/$ds"
    in_container python data_tools/tta_views.py mean --dirs "$d/sr" "$d"/tta{1..7} --out_dir "$d/view_mean"
    for m in sr view_mean esrnet pisasr osediff fidesr seesr; do
        if [ -f "$OUT/$ds/results_$m.json" ]; then echo "## $ds $m: done"; continue; fi
        echo "## $ds $m"
        in_container python data_tools/metrics.py --sr_dir "$d" --sample "$m" --gt_dir "$d/hr" --dataset "$ds" \
            --name "$m" --output_dir "$OUT"
    done
done
