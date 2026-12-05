#!/bin/bash
#SBATCH --job-name=onestep_setup
#SBATCH --partition=department_only
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%j.log
#
# One-time setup of the one-step models: a second virtual environment on the same container (~/venvs/onestep,
# requirements-onestep.txt, plus SAM 2) for train.py, test.py and the one-step baselines, the official code of the
# baselines and their weights:
#   preset/external/PiSA-SR, preset/external/OSEDiff,
#   preset/external/FreqOrtho-SR                         code at a pinned commit (GitHub archives)
#   preset/models/stable-diffusion-2-1-base             SD 2.1-base, safetensors only (*)
#   preset/models/pisasr/pisa_sr.pkl                    PiSA-SR weights (Google Drive folder of the authors)
#   preset/models/osediff/osediff.pkl                   OSEDiff weights (in the OSEDiff repository)
#   preset/models/freqortho/freqortho_sr.pkl            FreqOrtho-SR weights (Google Drive folder of the authors)
# (*) The official stabilityai repository is no longer public: the community mirror sd2-community is used. Only
#     safetensors and configs are downloaded (no pickle), and the VAE and text encoder are compared with the SD 2
#     base copy in preset/models/stable-diffusion-2-base, which should be identical.
#
# Usage (from the repository root): sbatch cluster/setup_onestep.sh
# Safe to re-run: what already exists is reused.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

PISASR_COMMIT=9c76e12e261d1980148738a0cff41e5e27d18c9f
OSEDIFF_COMMIT=cdd3b7b04850fa9bb7faf8f2187edd279cc96507
FREQORTHO_COMMIT=d81826fde0e84646c0c774c3ec6d583669f82210
FREQORTHO_WEIGHTS_FOLDER="https://drive.google.com/drive/folders/19UrZGeJZBJ5h4omqRmEOLqoTx-Mk36HF"
PISASR_WEIGHTS_FOLDER="https://drive.google.com/drive/folders/1oLetijWNd59xwJE5oU-eXylQBifxWdss"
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

echo "--- 2/5: Official code of the baselines (preset/external)"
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
fetch_repo PiSA-SR csslc/PiSA-SR "$PISASR_COMMIT"
fetch_repo OSEDiff cswry/OSEDiff "$OSEDIFF_COMMIT"
fetch_repo FreqOrtho-SR sonhm3029/FreqOrtho-SR "$FREQORTHO_COMMIT"   # its RAM code already uses the Hub id
# Their RAM code loads the BERT tokenizer from a path of the authors' machine; use the Hub id, as third_party/ram does
for repo in PiSA-SR OSEDiff; do
    sed -i "s|BertTokenizer.from_pretrained('/home/notebook/data/group/LowLevelLLM/LLM/bert-base-uncased', local_files_only=True)|BertTokenizer.from_pretrained('bert-base-uncased')|" \
        "preset/external/$repo/ram/models/utils.py"
done
grep -n "BertTokenizer.from_pretrained(" preset/external/*/ram/models/utils.py

echo "--- 3/5: Weights (preset/models)"
mkdir -p preset/models/osediff preset/models/pisasr preset/models/freqortho
cp -n preset/external/OSEDiff/preset/models/osediff.pkl preset/models/osediff/
if [ ! -f preset/models/pisasr/pisa_sr.pkl ]; then
    in_onestep gdown --folder "$PISASR_WEIGHTS_FOLDER" -O preset/models/pisasr
fi
if [ ! -f preset/models/freqortho/freqortho_sr.pkl ]; then
    in_onestep gdown --folder "$FREQORTHO_WEIGHTS_FOLDER" -O preset/models/freqortho
fi
ls -l preset/models/pisasr preset/models/osediff preset/models/freqortho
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
from diffusers import AutoencoderKL
from transformers import CLIPTextModel

print(f"torch {torch.__version__} | diffusers {diffusers.__version__} | peft {peft.__version__} | transformers {transformers.__version__}")
import sam2
print(f"sam2: ok ({sam2.__file__})")

# The degradations of the PiSA-SR training (archive/bibandsr/bibandsr/train.py) use basicsr of third_party and OpenCV
import sys
sys.path.append("third_party")
from basicsr.data.degradations import random_mixed_kernels
print("basicsr degradations: ok")

# The SD 2.1-base mirror: VAE and text encoder should equal those of SD 2 base (only the UNet was fine-tuned)
for name, cls in (("vae", AutoencoderKL), ("text_encoder", CLIPTextModel)):
    a = cls.from_pretrained("preset/models/stable-diffusion-2-1-base", subfolder=name).state_dict()
    b = cls.from_pretrained("preset/models/stable-diffusion-2-base", subfolder=name).state_dict()
    same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    print(f"SD 2.1-base mirror, {name}: {'identical to SD 2 base' if same else 'DIFFERENT from SD 2 base'}")

# The weights must load with the safe loader of torch 2.6 (weights_only=True, the default), as the test scripts do
for path in ["preset/models/osediff/osediff.pkl"] + glob.glob("preset/models/pisasr/*.pkl") + glob.glob("preset/models/freqortho/*.pkl"):
    sd = torch.load(path, weights_only=True)
    print(f"{path}: {len(sd)} entries, loaded with weights_only=True")
EOF

echo "--- 5/5: Tests"
in_onestep python -m pytest -q -p no:cacheprovider tests/test_collect_sr.py tests/test_onestep_sam.py

echo "Setup complete."
