#!/bin/bash
#SBATCH --job-name=reliability_probe
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Test v1 of the reliability maps (roadmap: rel-v1):
#   1. the UNet features of FreqOrtho on LSDIR, RealSR and DRealSR (data_tools/unet_features.py, one-step
#      environment) -> preset/datasets/unet_features/<dataset> (about 5 MB per image: ~95 GB for LSDIR);
#   2. the three probes (probe_reliability.py) -> preset/train_output/reliability_probe/$RUN/eval_best/results.json.
# Resumable: images with features are skipped. Needs cluster/reliability_data.sh, the FreqOrtho outputs of the test
# sets (cluster/onestep_baselines.sh) and the v0 head (cluster/reliability_head.sh).
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:v1probe" cluster/reliability_probe.sh
#   RUN=v1probe_norm PROBE_ARGS="--epochs 20 --norm_images 200" sbatch cluster/reliability_probe.sh   (features reused)

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

RUN="${RUN:-v1probe}"
echo "Run $RUN (${PROBE_ARGS:-}), code $(git rev-parse --short HEAD), node $(hostname)"

F="preset/datasets/unet_features"
features() {   # <LR dir> <saved SR dir> <output dir>
    in_onestep python data_tools/unet_features.py -i "$1" --sr_dir "$2" -o "$3"
}
features preset/datasets/train_datasets/LSDIR/lr preset/datasets/train_datasets/LSDIR/sr_freqortho "$F/LSDIR"
for ds in RealSR DRealSR; do
    features "preset/datasets/test_datasets/$ds/test_LR" "preset/datasets/output/freqortho/$ds/sample00" "$F/$ds"
done
du -sh "$F"

in_container python probe_reliability.py --run "$RUN" --workers "${SLURM_CPUS_PER_TASK:-8}" ${PROBE_ARGS:-}
