#!/bin/bash
# BiMaCoSR (ICML 2025, SinSR with 1-bit weights). Downloads only: run it on the login node.
#   preset/external/BiMaCoSR     official code at a pinned commit
#   preset/models/bimacosr       the released checkpoint and its config (Google Drive files of the README) and the
#                                VQ-GAN autoencoder_vq_f4.pth (ResShift release)
# The extra packages are those of SinSR (preset/external/sinsr_deps, reproduce/sinsr/setup.sh).
# Usage (from the repository root): bash reproduce/bimacosr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code BiMaCoSR Kai-Liu001/BiMaCoSR ad3ba32a733101649fb60a56142f12e89962e838
d="$REPRO_MODELS/bimacosr"
repro_gdrive_file 1vh2hhHmvrz-LE0uqPXBk7mE8XZ_8W-NN "$d/bimacosr.pth"
repro_gdrive_file 1LZfQG4bNb0IGoCTtPgk1YwO7FciPhHpp "$d/bimacosr.yaml"
repro_url https://github.com/zsyOAOA/ResShift/releases/download/v2.0/autoencoder_vq_f4.pth "$d/autoencoder_vq_f4.pth"
# The code reads the VQ-GAN from ./weights
ln -sfn ../../models/bimacosr "$REPRO_EXTERNAL/BiMaCoSR/weights"
mkdir -p "$REPRO_EXTERNAL/BiMaCoSR/struct"   # its quantized UNet writes its layer structure there when it is built
# two log files default to the authors' home folder: written in the code folder instead
sed -i "s#/home/yangkaicheng/Sin-SR-Quant/SinSR-main/##" "$REPRO_EXTERNAL/BiMaCoSR/utils/util_net.py" \
    "$REPRO_EXTERNAL/BiMaCoSR/models/quant_modules/utils/print_struct.py"
[ -f "$REPRO_EXTERNAL/sinsr_deps/.done" ] || bash reproduce/sinsr/setup.sh
ls -l "$d"
