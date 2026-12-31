#!/bin/bash
# TinySR (CVPR 2026 Findings, TSD-SR pruned in depth). Downloads only: run it on the login node.
#   preset/external/TinySR       official code at a pinned commit (with the prompt embeddings dataset/default)
#   preset/models/tinysr         checkpoint/ of the Google Drive folder of the README: the pruned backbone
#                                tinybackbone/prune-12-merge-tinysr, the tiny VAE vae/separable and the LoRA tinysr
#   ~/venvs/repro_sd3            shared with TSD-SR (reproduce/tsdsr/setup.sh)
# Usage (from the repository root): bash reproduce/tinysr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code TinySR Microtreei/TinySR 880144a7614ffae4c10a5db96af6abfd4cd60a08
in_onestep python reproduce/gdrive_pick.py https://drive.google.com/drive/folders/1rjij8Myihb03fd9Ar7lwYVjc3lJzKCoW \
    "$REPRO_MODELS/tinysr" checkpoint/
repro_venv sd3 diffusers==0.29.1 transformers==4.49.0 peft==0.15.0 accelerate loralib==0.1.2 sentencepiece protobuf einops
ls -lR "$REPRO_MODELS/tinysr" | grep -v "^total"
