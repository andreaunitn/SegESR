#!/bin/bash
#SBATCH --job-name=hr_mask_data
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Oracle training data: the SAM 2 inputs of LSDIR computed on the GT images (gt/, 512 x 512 like sr_bicubic/) instead of
# the bicubic-upsampled LR, in LSDIR/{sam_embeds_hr,seg_embeds_hr}, and the training folder LSDIR_hrsam that links
# everything else to LSDIR. Training on it (train.py --data_dir) gives the upper bound of the SAM 2 conditioning with
# the true scene structure; test it with SAM_ORACLE=1 cluster/onestep_baselines.sh.
# Resumable: images whose inputs exist already are skipped.
#
# Usage (from the repository root):
#   sbatch cluster/hr_mask_data.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

SRC="preset/datasets/train_datasets/LSDIR"
DST="preset/datasets/train_datasets/LSDIR_hrsam"

in_onestep python data_tools/sam_processing.py --image_dir "$SRC/gt" \
    --embed_dir "$SRC/sam_embeds_hr" --logit_dir "$SRC/seg_embeds_hr" --skip_existing

mkdir -p "$DST"
for d in gt lr sr_bicubic tag; do
    ln -sfn "../LSDIR/$d" "$DST/$d"
done
ln -sfn ../LSDIR/sam_embeds_hr "$DST/sam_embeds"
ln -sfn ../LSDIR/seg_embeds_hr "$DST/seg_embeds"
echo "GT images: $(ls "$SRC/gt" | wc -l), SAM 2 inputs from the GT: $(ls "$SRC/sam_embeds_hr" | wc -l)"
