#!/bin/bash
#SBATCH --job-name=seg_hallucination
#SBATCH --partition=department_only
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log
#
# Segmentation-based hallucination metrics (data_tools/seg_hallucination.py: SAM 2 segments and Mask2Former classes of
# the SR outputs against those of the GT) of the models in NAMES, one dataset after the other. The GT label maps are
# cached in preset/datasets/seg_cache/<dataset>/, Mask2Former is downloaded once to preset/models/.
#
# Usage (from the repository root):
#   sbatch cluster/seg_hallucination.sh                                   # the default models, RealSR and DRealSR
#   NAMES="freqortho freqortho_sam_full" DATASETS=DIV2K LIMIT=500 sbatch cluster/seg_hallucination.sh
#   SEGMENTERS=m2f sbatch cluster/seg_hallucination.sh
# Results: python3 data_tools/results_table.py --prefix seghall

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

read -r -a datasets <<< "${DATASETS:-RealSR DRealSR}"
read -r -a names <<< "${NAMES:-freqortho freqortho_sam_full freqortho_sam_full_noimage freqortho_sam_full_nomask freqortho_sam_mask_only}"
read -r -a segmenters <<< "${SEGMENTERS:-sam2 m2f}"

for dataset in "${datasets[@]}"; do
    in_onestep python -W ignore data_tools/seg_hallucination.py --dataset "$dataset" --names "${names[@]}" \
        --segmenters "${segmenters[@]}" ${LIMIT:+--limit "$LIMIT"}
done
