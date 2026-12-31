#!/bin/bash
# StableSR (IJCV 2024, multi-step: time-aware encoder on SD 2.1, the 512 model, 200 DDPM steps). Downloads only: run
# it on the login node.
#   preset/external/StableSR     official code at a pinned commit
#   preset/models/stablesr       stablesr_000117.ckpt and vqgan_cfw_00011.ckpt (Hugging Face Iceclear/StableSR)
#   ~/.cache/huggingface         its text encoder, open_clip ViT-H-14 laion2b_s32b_b79k, so the job runs offline
#   ~/venvs/repro_stablesr       the LDM stack of its requirements.txt in versions that run on Python 3.11 and the
#                                container torch (pytorch-lightning 1.9.5 instead of 1.4.2, taming-transformers
#                                and OpenAI CLIP from their packages; open_clip 2.20, sequence-first as its text
#                                encoder expects)
# Usage (from the repository root): bash reproduce/stablesr/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code StableSR IceClear/StableSR 398ee9383777e255540ea027a704c8ce1f32145b
repro_hf Iceclear/StableSR "$REPRO_MODELS/stablesr" stablesr_000117.ckpt vqgan_cfw_00011.ckpt
repro_venv stablesr pytorch-lightning==1.9.5 omegaconf einops transformers==4.37.2 open-clip-torch==2.20.0 kornia \
    taming-transformers-rom1504 ftfy regex imageio opencv-python-headless scipy scikit-image matplotlib scikit-learn \
    "clip @ https://github.com/openai/CLIP/archive/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6.zip"
in_repro stablesr python -c "import open_clip; open_clip.create_model_and_transforms('ViT-H-14', \
    pretrained='laion2b_s32b_b79k'); print('text encoder cached')"
# taming builds an LPIPS (unused at inference) whose weights it downloads from heibox.uni-heidelberg.de, unreachable
# from the cluster, into a path relative to the code folder: the same file (same md5) from the lpips package
lp="$REPRO_EXTERNAL/StableSR/taming/modules/autoencoder/lpips"
mkdir -p "$lp"
if [ ! -f "$lp/vgg.pth" ]; then
    whl="$(mktemp -d)"
    in_repro stablesr pip download -q --no-deps -d "$whl" lpips==0.1.4
    in_repro stablesr python -m zipfile -e "$whl"/lpips-*.whl "$whl"
    cp "$whl/lpips/weights/v0.1/vgg.pth" "$lp/vgg.pth"
    rm -rf "$whl"
fi
md5sum "$lp/vgg.pth"
ls -l "$REPRO_MODELS/stablesr"
