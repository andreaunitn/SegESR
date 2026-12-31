#!/bin/bash
# TSD-SR (CVPR 2025, one-step SD3 with target score distillation; the teacher of TinySR). Downloads only: run it on the
# login node.
#   preset/external/TSD-SR       official code at a pinned commit
#   preset/models/sd3-medium     SD3-medium in the diffusers format, transformer and VAE only (Hugging Face, gated: the
#                                token in ~/.cache/huggingface must have accepted the license)
#   preset/models/tsdsr          checkpoint/tsdsr-mse (the weights of the README evaluation) and the prompt
#                                embeddings dataset/default (Google Drive folder of the README)
#   ~/venvs/repro_sd3            the package versions of its requirements.txt (diffusers 0.29.1, transformers 4.49.0,
#                                peft 0.15.0), shared with TinySR
# Usage (from the repository root): bash reproduce/tsdsr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code TSD-SR Microtreei/TSD-SR e901821469ea1031808a922791ee00bb65ba419d
repro_hf stabilityai/stable-diffusion-3-medium-diffusers "$REPRO_MODELS/sd3-medium" model_index.json \
    "transformer/*" "vae/*" "scheduler/*"
in_onestep python reproduce/gdrive_pick.py https://drive.google.com/drive/folders/1XJY9Qxhz0mqjTtgDXr07oFy9eJr8jphI \
    "$REPRO_MODELS/tsdsr" checkpoint/tsdsr-mse/ dataset/default/
repro_venv sd3 diffusers==0.29.1 transformers==4.49.0 peft==0.15.0 accelerate loralib==0.1.2 sentencepiece protobuf einops
ls -lR "$REPRO_MODELS/tsdsr" | grep -v "^total"
