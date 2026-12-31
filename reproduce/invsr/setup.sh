#!/bin/bash
# InvSR (CVPR 2025, diffusion inversion on SD-Turbo; one step). Downloads only: run it on the login node.
#   preset/external/InvSR        official code at a pinned commit (it ships its own copy of diffusers, installed from
#                                there as the README says: pip install -e ".[torch]")
#   preset/models/sd-turbo-cache SD-Turbo in the Hugging Face cache layout (reproduce/sd_turbo.sh)
#   preset/models/invsr          noise_predictor_sd_turbo_v5.pth (Hugging Face OAOA/InvSR)
#   ~/venvs/repro_invsr          its diffusers copy and the packages of its requirements.txt that inference needs
# Usage (from the repository root): bash reproduce/invsr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code InvSR zsyOAOA/InvSR 609788cd076f1990e38d3912092ca67286e1e0bc
bash reproduce/sd_turbo.sh
repro_hf OAOA/InvSR "$REPRO_MODELS/invsr" noise_predictor_sd_turbo_v5.pth
repro_venv invsr -e "$REPRO_EXTERNAL/InvSR" transformers==4.37.2 python-box omegaconf loguru einops \
    opencv-python-headless==4.10.0.84 sentencepiece protobuf accelerate scipy scikit-image
ls -l "$REPRO_MODELS/invsr"
