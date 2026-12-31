#!/bin/bash
# DiffBIR (ECCV 2024, multi-step: IRControlNet on SD 2.1, the v2 model of its README, 50 steps). Downloads only: run
# it on the login node.
#   preset/external/DiffBIR      official code at a pinned commit; weights/ links to preset/models/diffbir
#   preset/models/diffbir        the files its code would download into weights/: v2.pth (Hugging Face
#                                lxq007/DiffBIR-v2), BSRNet.pth (the stage-1 model of v2, KAIR release) and the LDM
#                                checkpoint v2-1_512-ema-pruned.ckpt (no longer in stabilityai: the sd2-community mirror)
#   ~/venvs/repro_diffbir        the package versions of its requirements.txt on the container torch (OpenCV 4.10,
#                                built for the numpy 2 of the container, instead of 4.9; without
#                                xformers, gradio, bitsandbytes: not used by the inference below)
# Usage (from the repository root): bash reproduce/diffbir/setup.sh
set -euo pipefail
source cluster/env.sh
source reproduce/common.sh

repro_code DiffBIR XPixelGroup/DiffBIR 5c2d6c177c3f2965e6d33a32931248d242ef7b3d
d="$REPRO_MODELS/diffbir"
repro_url https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/v2.pth "$d/v2.pth"
repro_url https://github.com/cszn/KAIR/releases/download/v1.0/BSRNet.pth "$d/BSRNet.pth"
repro_url https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main/v2-1_512-ema-pruned.ckpt \
    "$d/v2-1_512-ema-pruned.ckpt"
ln -sfn ../../models/diffbir "$REPRO_EXTERNAL/DiffBIR/weights"
repro_venv diffbir omegaconf==2.3.0 accelerate==0.28.0 einops==0.7.0 opencv-python-headless==4.10.0.84 scipy ftfy \
    regex timm==0.9.16 pytorch-lightning==2.2.1 lpips==0.1.4 facexlib==0.3.0 torchsde==0.2.6 transformers==4.37.2 \
    tokenizers==0.15.1 sentencepiece fairscale==0.4.4 open-clip-torch pandas
# facexlib pulls opencv-python, whose GUI libraries the container lacks: keep only the headless build
if in_repro diffbir pip show -q opencv-python 2>/dev/null; then
    in_repro diffbir pip uninstall -q -y opencv-python
    in_repro diffbir pip install -q --force-reinstall --no-deps opencv-python-headless==4.10.0.84
fi
ls -l "$d"
