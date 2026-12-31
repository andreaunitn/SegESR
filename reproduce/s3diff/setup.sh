#!/bin/bash
# S3Diff (ECCV 2024, one-step SD-Turbo with degradation-guided LoRA). Downloads only: run it on the login node.
#   preset/external/S3Diff       official code at a pinned commit (with the degradation estimator assets/mm-realsr)
#   preset/models/sd-turbo       SD-Turbo in the diffusers format (Hugging Face stabilityai/sd-turbo; also InvSR)
#   preset/models/s3diff         s3diff.pkl (Hugging Face zhangap/S3Diff)
#   ~/venvs/repro_s3diff         the package versions of its requirements.txt (diffusers 0.25.1, peft 0.10.0,
#                                transformers 4.35.2, ...) on the container torch
# Usage (from the repository root): bash reproduce/s3diff/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code S3Diff ArcticHare105/S3Diff 6a2e0a47676f2f01fccdfd4e940077d3038d953e
bash reproduce/sd_turbo.sh
repro_hf zhangap/S3Diff "$REPRO_MODELS/s3diff" s3diff.pkl
repro_venv s3diff diffusers==0.25.1 peft==0.10.0 transformers==4.35.2 huggingface_hub==0.22.2 accelerate==0.25.0 \
    open-clip-torch omegaconf einops timm tensorboard opencv-python-headless scipy scikit-image
ls -l "$REPRO_MODELS/s3diff"
