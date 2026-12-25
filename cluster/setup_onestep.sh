#!/bin/bash
#SBATCH --job-name=onestep_setup
#SBATCH --partition=department_only
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%j.log
#
# One-time setup of FreqOrtho-SR: a second virtual environment on the same container (~/venvs/onestep,
# requirements-onestep.txt, plus SAM 2) for train.py and test.py, the official code and the weights:
#   preset/external/FreqOrtho-SR                         code at a pinned commit (GitHub archive)
#   preset/models/stable-diffusion-2-1-base             SD 2.1-base, safetensors only (*)
#   preset/models/freqortho/freqortho_sr.pkl            FreqOrtho-SR weights (Google Drive folder of the authors)
# (*) The official stabilityai repository is no longer public: the community mirror sd2-community is used. Only
#     safetensors and configs are downloaded (no pickle).
# The other one-step baselines (PiSA-SR, OSEDiff) were set up by earlier versions of this script; their code and
# weights are archived in preset/archive/{external,models}.
#
# Usage (from the repository root): sbatch cluster/setup_onestep.sh
# Safe to re-run: what already exists is reused.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

FREQORTHO_COMMIT=d81826fde0e84646c0c774c3ec6d583669f82210
FREQORTHO_WEIGHTS_FOLDER="https://drive.google.com/drive/folders/19UrZGeJZBJ5h4omqRmEOLqoTx-Mk36HF"
SD21_MIRROR=sd2-community/stable-diffusion-2-1-base

echo "--- 1/5: Virtual environment -> $ONESTEP_VENV"
if [ ! -d "$ONESTEP_VENV" ]; then
    singularity exec "$SEGESR_SIF" python -m venv --system-site-packages "$ONESTEP_VENV"
fi
in_onestep bash -c '
    set -euo pipefail
    pip install --upgrade pip
    # Pin the container torch / torchvision, so that no package can replace them
    python -c "import torch, torchvision; print(f\"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\")" \
        > "$VIRTUAL_ENV/constraints.txt"
    pip install -r requirements-onestep.txt -c "$VIRTUAL_ENV/constraints.txt"

    # SAM 2, for SegESR on FreqOrtho-SR (train.py, test.py): as in cluster/setup_env.sh, without build isolation (the
    # extension is compiled against the container torch) and from the GitHub archive (the container has no git)
    if ! python -c "import sam2" 2>/dev/null; then
        pip install --no-build-isolation "https://github.com/facebookresearch/sam2/archive/refs/heads/main.zip" \
            -c "$VIRTUAL_ENV/constraints.txt"
    fi
'

echo "--- 2/5: Official code of FreqOrtho-SR (preset/external)"
mkdir -p preset/external
fetch_repo() {   # fetch_repo <name> <github owner/repo> <commit>
    local dir="preset/external/$1"
    if [ ! -f "$dir/.commit" ] || [ "$(cat "$dir/.commit")" != "$3" ]; then
        rm -rf "$dir" && mkdir -p "$dir"
        curl -sSfL "https://github.com/$2/archive/$3.tar.gz" | tar -xz -C "$dir" --strip-components=1
        echo "$3" > "$dir/.commit"
    fi
    echo "$1 at $(cat "$dir/.commit")"
}
fetch_repo FreqOrtho-SR sonhm3029/FreqOrtho-SR "$FREQORTHO_COMMIT"

echo "--- 3/5: Weights (preset/models)"
mkdir -p preset/models/freqortho
if [ ! -f preset/models/freqortho/freqortho_sr.pkl ]; then
    in_onestep gdown --folder "$FREQORTHO_WEIGHTS_FOLDER" -O preset/models/freqortho
fi
ls -l preset/models/freqortho
in_onestep python - "$SD21_MIRROR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
patterns = ["model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
            "text_encoder/config.json", "text_encoder/model.safetensors",
            "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
snapshot_download(sys.argv[1], local_dir="preset/models/stable-diffusion-2-1-base", allow_patterns=patterns)
EOF

echo "--- 4/5: Checks"
in_onestep python - <<'EOF'
import glob, torch, diffusers, lpips, peft, transformers

print(f"torch {torch.__version__} | diffusers {diffusers.__version__} | peft {peft.__version__} | transformers {transformers.__version__}")
import sam2
print(f"sam2: ok ({sam2.__file__})")

# The weights must load with the safe loader of torch 2.6 (weights_only=True, the default), as the test scripts do
for path in glob.glob("preset/models/freqortho/*.pkl"):
    sd = torch.load(path, weights_only=True)
    print(f"{path}: {len(sd)} entries, loaded with weights_only=True")
EOF

echo "--- 5/5: Tests"
in_onestep python -m pytest -q -p no:cacheprovider tests/test_collect_sr.py tests/test_onestep_sam.py

echo "Setup complete."
