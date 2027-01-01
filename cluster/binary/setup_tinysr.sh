#!/bin/bash
# Environment for training binary TinySR (train.py --base tinysr, roadmap: binary-tinysr). Downloads only: run it on
# the login node, after reproduce/tinysr/setup.sh (the TinySR code and weights).
#   ~/venvs/repro_tinysr_train   the packages of the TinySR environment (reproduce/tsdsr, diffusers 0.29.1) plus lpips
#                                for train.py, on the container torch; the shared repro_sd3 stays as it is
# Then: bash cluster/binary/tinysr_check.sh (the cheap test), or RUN=<run> TRAIN_ENV=tinysr TRAIN_ARGS="--base tinysr ..."
# sbatch cluster/onestep_train.sh
# Usage (from the repository root): bash cluster/binary/setup_tinysr.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

[ -f "$REPRO_EXTERNAL/TinySR/models/tinysr/tinysd3.py" ] || { echo "TinySR code missing: bash reproduce/tinysr/setup.sh first"; exit 1; }
repro_venv tinysr_train diffusers==0.29.1 transformers==4.49.0 peft==0.15.0 accelerate loralib==0.1.2 sentencepiece \
    protobuf einops lpips==0.1.4
in_repro tinysr_train python -c "import diffusers, lpips; print('diffusers', diffusers.__version__, '+ lpips')"
