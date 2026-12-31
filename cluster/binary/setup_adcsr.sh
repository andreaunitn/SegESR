#!/bin/bash
# Environment for training binary AdcSR (train.py --base adcsr, roadmap: binary-adcsr). Downloads only: run it on the
# login node, after reproduce/adcsr/setup.sh (the AdcSR code and weights).
#   ~/venvs/repro_adcsr_train    the packages of the AdcSR environment (its code needs diffusers 0.32) plus lpips for
#                                train.py, on the container torch
# Then: RUN=<run> TRAIN_ENV=adcsr TRAIN_ARGS="--base adcsr ..." sbatch cluster/onestep_train.sh
# Usage (from the repository root): bash cluster/binary/setup_adcsr.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

[ -f "$REPRO_EXTERNAL/AdcSR/model.py" ] || { echo "AdcSR code missing: bash reproduce/adcsr/setup.sh first"; exit 1; }
repro_venv adcsr_train diffusers==0.32.2 transformers==4.37.2 peft==0.13.2 timm==0.9.16 loralib==0.1.2 \
    fairscale==0.4.13 omegaconf==2.3.0 pytorch-lightning==2.4.0 lpips==0.1.4
in_repro adcsr_train python -c "import diffusers, lpips; print('diffusers', diffusers.__version__, '+ lpips')"
