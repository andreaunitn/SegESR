#!/bin/bash
# SinSR (CVPR 2024, one-step distillation of ResShift; the base model of BiMaCoSR). Downloads only: run it on the
# login node.
#   preset/external/SinSR        official code at a pinned commit; weights/ links to preset/models/sinsr
#   preset/external/sinsr_deps   loguru and scikit-image, missing in the one-step environment (--target, --no-deps)
#   preset/models/sinsr          SinSR_v1.pth and the VQ-GAN autoencoder_vq_f4.pth (GitHub releases)
# Usage (from the repository root): bash reproduce/sinsr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code SinSR wyf0912/SinSR f1735490e980162435391162ddd18c0642327c5b
ln -sfn ../../models/sinsr "$REPRO_EXTERNAL/SinSR/weights"
repro_url https://github.com/wyf0912/SinSR/releases/download/v1.0/SinSR_v1.pth "$REPRO_MODELS/sinsr/SinSR_v1.pth"
repro_url https://github.com/zsyOAOA/ResShift/releases/download/v2.0/autoencoder_vq_f4.pth \
    "$REPRO_MODELS/sinsr/autoencoder_vq_f4.pth"
deps="$REPRO_EXTERNAL/sinsr_deps"
if [ ! -f "$deps/.done" ]; then
    in_onestep pip install -q --no-deps --target "$deps" loguru==0.7.2 scikit-image==0.24.0 imageio==2.36.1 \
        tifffile==2024.12.12 lazy_loader==0.4
    touch "$deps/.done"
fi
ls -l "$REPRO_MODELS/sinsr"
