#!/bin/bash
# AdcSR (CVPR 2025, OSEDiff pruned by 74% and distilled). Downloads only: run it on the login node.
#   preset/external/AdcSR        official code at a pinned commit
#   preset/models/adcsr          net_params_200.pkl and pretrained/halfDecoder.ckpt (Hugging Face Guaishou74851/AdcSR)
#   ~/venvs/repro_adcsr          the package versions of its requirements.txt (diffusers 0.32.2, peft 0.13.2, ...) on
#                                the container torch
# SD 2.1-base is ours (preset/models/stable-diffusion-2-1-base).
# Usage (from the repository root): bash reproduce/adcsr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code AdcSR Guaishou74851/AdcSR d0b2871e3de9f877e4aebb9bfaf23227b22ac25d
repro_hf Guaishou74851/AdcSR "$REPRO_MODELS/adcsr.hf" weight/net_params_200.pkl weight/pretrained/halfDecoder.ckpt
mkdir -p "$REPRO_MODELS/adcsr"
ln -sfn ../adcsr.hf/weight/net_params_200.pkl "$REPRO_MODELS/adcsr/net_params_200.pkl"
ln -sfn ../adcsr.hf/weight/pretrained "$REPRO_MODELS/adcsr/pretrained"
repro_venv adcsr diffusers==0.32.2 transformers==4.37.2 peft==0.13.2 timm==0.9.16 loralib==0.1.2 fairscale==0.4.13 \
    omegaconf==2.3.0 pytorch-lightning==2.4.0
ls -lL "$REPRO_MODELS/adcsr" "$REPRO_MODELS/adcsr/pretrained"
