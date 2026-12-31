#!/bin/bash
#
# One-time setup of the PassionSR baseline (CVPR 2025, post-training quantization of OSEDiff, 8 and 6 bits), in the
# environment of cluster/setup_onestep.sh (run that first). Downloads only: run it on the login node.
#   preset/external/PassionSR          PassionSR code at a pinned commit (GitHub archive; the repository has no license)
#   preset/external/passionsr_deps     the packages it needs and the one-step environment lacks (pytorch_lightning,
#                                      kornia, ...), installed with --target and --no-deps so nothing else changes
#   preset/models/passionsr            its calibrated weights (Google Drive folder of the README): U_W8A8, U_W6A6
#                                      (UNet only), UV_W8A8, UV_W6A6 (UNet and VAE)
#   preset/external/passionsr_deps/convert_diffusers_to_sd.py   the official diffusers script (v0.25.0) that maps
#                                      diffusers weights to the original LDM format: PassionSR builds SD 2.1-base from
#                                      the LDM checkpoint v2-1_512-ema-pruned.ckpt, no longer on Hugging Face, so
#                                      reproduce/passionsr/passionsr_test.py converts our diffusers UNet and VAE instead
# The OSEDiff weights it quantizes ship with its code (preset/models/osediff.ckpt there).
# Inference: reproduce/passionsr/infer.sh (reproduce/passionsr/passionsr_test.py), through
#   cluster/onestep_baselines.sh (models passionsr_u_w8a8, ...).
#
# Usage (from the repository root): bash reproduce/passionsr/setup.sh
# Safe to re-run: what already exists is reused.

set -euo pipefail

source cluster/env.sh

PASSIONSR_COMMIT=3c5ddcc02581eec4510dd39751b4f6b23f0496be
DRIVE_FOLDER=1F-1DDPcBIp29gvxCxgNL-l3FqphGVLY4

echo "--- 1/4: PassionSR code (preset/external/PassionSR)"
dir=preset/external/PassionSR
if [ ! -f "$dir/.commit" ] || [ "$(cat "$dir/.commit")" != "$PASSIONSR_COMMIT" ]; then
    rm -rf "$dir" && mkdir -p "$dir"
    curl -sSfL "https://github.com/libozhu03/PassionSR/archive/$PASSIONSR_COMMIT.tar.gz" | tar -xz -C "$dir" --strip-components=1
    echo "$PASSIONSR_COMMIT" > "$dir/.commit"
fi
echo "PassionSR at $(cat "$dir/.commit")"

echo "--- 2/4: Packages (preset/external/passionsr_deps)"
deps=preset/external/passionsr_deps
if [ ! -f "$deps/.done" ]; then
    rm -rf "$deps"
    in_onestep pip install -q --no-deps --target "$deps" pytorch_lightning==1.9.5 torchmetrics==1.3.2 \
        lightning-utilities==0.11.2 kornia==0.7.1
    touch "$deps/.done"
fi
ls "$deps"

echo "--- 3/4: Weights (preset/models/passionsr) and the conversion script"
curl -sSfL -o "$deps/convert_diffusers_to_sd.py" \
    https://raw.githubusercontent.com/huggingface/diffusers/v0.25.0/scripts/convert_diffusers_to_original_stable_diffusion.py
if [ ! -f preset/models/passionsr/.done ]; then
    mkdir -p preset/models/passionsr
    in_onestep gdown --folder "https://drive.google.com/drive/folders/$DRIVE_FOLDER" -O preset/models/passionsr
    touch preset/models/passionsr/.done
fi
ls -lR preset/models/passionsr | grep -v "^total"

echo "--- 4/4: Checks"
du -sh "$dir" "$deps" preset/models/passionsr
echo "Setup complete."
