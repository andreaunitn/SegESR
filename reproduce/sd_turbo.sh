#!/bin/bash
# SD-Turbo for S3Diff and InvSR, downloaded once (login node):
#   preset/models/sd-turbo           diffusers format (model_index, unet, vae, text_encoder, tokenizer, scheduler)
#   preset/models/sd-turbo-cache     the same files in the Hugging Face cache layout, which InvSR reads (cache_dir)
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

patterns=(model_index.json "unet/*.json" "unet/diffusion_pytorch_model.fp16.safetensors"
          "unet/diffusion_pytorch_model.safetensors" "vae/*" "text_encoder/*" "tokenizer/*" "scheduler/*")
repro_hf stabilityai/sd-turbo "$REPRO_MODELS/sd-turbo" "${patterns[@]}"
if [ ! -f "$REPRO_MODELS/sd-turbo-cache/.done" ]; then
    in_onestep python - "$REPRO_MODELS/sd-turbo-cache" "${patterns[@]}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/sd-turbo", cache_dir=sys.argv[1], allow_patterns=sys.argv[2:])
PY
    touch "$REPRO_MODELS/sd-turbo-cache/.done"
fi
