#!/bin/bash
# Build a SegESR training folder from a directory of HR images.
#
# Usage: ./scripts/prepare_data.sh GT_DIR [SAVE_DIR]
#   GT_DIR    folder(s) of HR images (quote and space-separate multiple folders)
#   SAVE_DIR  output training folder (default: preset/datasets/train_datasets/LSDIR)
#
# Environment variables:
#   EPOCHS       degradation epochs for make_paired_data.py (default: 1)
#   WITH_GT_SEG  "true" to also save SAM 2 binary masks of the GT images in 'gt_seg/' (default: false)
#
# Resulting layout (read by train.py):
#   SAVE_DIR/gt  sr_bicubic  lr  tag  sam_embeds  seg_embeds  [gt_seg]
# (The SeeSR-based SegESR also needed DAPE embeddings: archive/segesr_seesr/data_tools/make_dape_embeds.py.)

set -euo pipefail

cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
    echo "Usage: $0 GT_DIR [SAVE_DIR]"
    exit 1
fi

read -r -a GT_DIRS <<< "$1"
SAVE_DIR="${2:-preset/datasets/train_datasets/LSDIR}"
EPOCHS="${EPOCHS:-1}"
WITH_GT_SEG="${WITH_GT_SEG:-false}"

export PYTHONWARNINGS="ignore"

echo "--- Step 1/3: Degraded LR / GT pairs ---"
# Run once: regenerating the pairs would no longer match the tags and embeddings of the next steps
PAIRS_DONE="$SAVE_DIR/.paired_data.done"
if [ -f "$PAIRS_DONE" ]; then
    echo "Pairs already generated (delete '$PAIRS_DONE' to regenerate them)."
else
    python data_tools/make_paired_data.py --gt_path "${GT_DIRS[@]}" --save_dir "$SAVE_DIR" --epoch "$EPOCHS"
    touch "$PAIRS_DONE"
fi

echo "--- Step 2/3: RAM tags ---"
python data_tools/make_tags.py --root_path "$SAVE_DIR" --skip_existing

echo "--- Step 3/3: SAM 2 embeddings and mask logits ---"
python data_tools/sam_processing.py \
    --image_dir "$SAVE_DIR/sr_bicubic" \
    --embed_dir "$SAVE_DIR/sam_embeds" \
    --logit_dir "$SAVE_DIR/seg_embeds" \
    --skip_existing

if [ "$WITH_GT_SEG" = true ]; then
    echo "--- Extra: SAM 2 masks of the GT images ---"
    python data_tools/sam_processing.py \
        --image_dir "$SAVE_DIR/gt" \
        --mask_dir "$SAVE_DIR/gt_seg" \
        --skip_existing
fi

echo "Done. Training data written to '$SAVE_DIR'."
