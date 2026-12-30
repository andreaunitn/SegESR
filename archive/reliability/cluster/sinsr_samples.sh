#!/bin/bash
#SBATCH --job-name=sinsr_samples
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Baseline of Adame et al. 2025 for the conformal masks (roadmap: rel-adame): 9 one-step SinSR samples per LR of
# RealSR and DRealSR (data_tools/sinsr_samples.py) -> preset/datasets/output/sinsr_samples/<dataset>/s<m>.
# Then, locally: conformal_reliability.py --sinsr. Resumable per sample.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:sinsr" cluster/sinsr_samples.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
echo "Run sinsr, code $(git rev-parse --short HEAD), node $(hostname)"

for ds in ${DATASETS:-RealSR DRealSR}; do
    echo "## $ds"
    in_onestep python data_tools/sinsr_samples.py -i "preset/datasets/test_datasets/$ds/test_LR" \
        -o "preset/datasets/output/sinsr_samples/$ds" --samples "${SAMPLES:-9}"
done
du -sh preset/datasets/output/sinsr_samples
