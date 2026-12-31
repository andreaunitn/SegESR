#!/bin/bash
# ResShift (NeurIPS 2023 / TPAMI 2024, multi-step: the v3 model, 4 steps; the teacher of SinSR and BiMaCoSR).
# Downloads only: run it on the login node.
#   preset/external/ResShift     official code at a pinned commit; weights/ links to preset/models/resshift
#   preset/models/resshift       resshift_realsrx4_s4_v3.pth and autoencoder_vq_f4.pth (GitHub releases)
# The extra packages are those of SinSR (preset/external/sinsr_deps, reproduce/sinsr/setup.sh).
# Usage (from the repository root): bash reproduce/resshift/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code ResShift zsyOAOA/ResShift bb03b7d21614cace01787e097c8a6ab6b945227d
ln -sfn ../../models/resshift "$REPRO_EXTERNAL/ResShift/weights"
repro_url https://github.com/zsyOAOA/ResShift/releases/download/v2.0/resshift_realsrx4_s4_v3.pth \
    "$REPRO_MODELS/resshift/resshift_realsrx4_s4_v3.pth"
repro_url https://github.com/zsyOAOA/ResShift/releases/download/v2.0/autoencoder_vq_f4.pth \
    "$REPRO_MODELS/resshift/autoencoder_vq_f4.pth"
[ -f "$REPRO_EXTERNAL/sinsr_deps/.done" ] || bash reproduce/sinsr/setup.sh
ls -l "$REPRO_MODELS/resshift"
