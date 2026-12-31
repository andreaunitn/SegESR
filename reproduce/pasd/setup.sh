#!/bin/bash
# PASD (ECCV 2024, multi-step: pixel-aware ControlNet on SD 1.5). Downloads only: run it on the login node.
#   preset/external/PASD         official code at a pinned commit
#   preset/models/pasd           pasd/checkpoint-100000 and its scheduler (Hugging Face yangtao9009/PASD)
#   preset/models/sd15           SD 1.5 in the diffusers format (the runwayml repository is gone: the
#                                stable-diffusion-v1-5 mirror), fp32 safetensors only
#   ~/.cache/huggingface         the captioner of its default prompt (open_clip coca_ViT-L-14,
#                                mscoco_finetuned_laion2B-s13B-b90k), downloaded here so the job runs offline
#   ~/venvs/repro_pasd           diffusers 0.29.2 (its requirements.txt) and the rest on the container torch;
#                                open_clip 2.24 (2024, as the code): with transformers 4.37 (its CoCa beam search
#                                breaks with the boolean-tensor stopping criteria of transformers 4.39+, open_clip 3+
#                                with transformers older than 4.4x)
# Usage (from the repository root): bash reproduce/pasd/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code PASD yangxy/PASD 396f9ac24f9fa2b9787658bd9eea31729e51f264
repro_hf yangtao9009/PASD "$REPRO_MODELS/pasd" "pasd/checkpoint-100000/unet/*" "pasd/checkpoint-100000/controlnet/*" \
    "pasd/scheduler/*"
repro_hf stable-diffusion-v1-5/stable-diffusion-v1-5 "$REPRO_MODELS/sd15" model_index.json "scheduler/*" \
    "text_encoder/config.json" "text_encoder/model.safetensors" "tokenizer/*" "vae/config.json" \
    "vae/diffusion_pytorch_model.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.safetensors" \
    "feature_extractor/*"
repro_venv pasd diffusers==0.29.2 transformers==4.37.2 accelerate open-clip-torch==2.24.0 einops omegaconf \
    opencv-python-headless safetensors
in_repro pasd python -c "import open_clip; open_clip.create_model_and_transforms(model_name='coca_ViT-L-14', \
    pretrained='mscoco_finetuned_laion2B-s13B-b90k'); print('captioner cached')"
ls -l "$REPRO_MODELS/pasd/pasd"
