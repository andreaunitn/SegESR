#!/bin/bash
#SBATCH --job-name=view_oracle_div2k
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.log
#
# Oracle test of the view fusion (roadmap: view-fusion) on synthetic degradations, the same process as the training
# of FreqOrtho (DIV2K validation crops, StableSR protocol), to separate the information limit from the domain shift
# of RealSR / DRealSR:
# 1. a random subset of N images (seed 0) of DIV2K, linked as preset/datasets/test_datasets/DIV2K_sub$N;
# 2. FreqOrtho on its 7 other views (cluster/tta_reliability.sh) -> preset/datasets/output/freqortho_tta/DIV2K_sub$N;
# 3. preset/datasets/reliability_eval/DIV2K_sub$N/{sr,hr,tta1..tta7} as links (sr: the existing FreqOrtho outputs);
# 4. view_oracle_probe.py -> preset/train_output/view_fusion/oracle_div2k.json.
#
# Usage (from the repository root):
#   sbatch --comment="code:<rev> run:oracle_div2k" cluster/view_oracle_div2k.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
N="${N:-200}"
DS="DIV2K_sub$N"
echo "Run oracle_div2k ($DS), code $(git rev-parse --short HEAD), node $(hostname)"

in_container python - "$N" <<'PY'
import sys
from pathlib import Path
import numpy as np
n, root = int(sys.argv[1]), Path.cwd()
src = root / "preset/datasets/test_datasets/DIV2K"
names = sorted(p.name for p in (src / "test_LR").glob("*.png"))
names = sorted(np.random.default_rng(0).choice(names, n, replace=False))
ds = f"DIV2K_sub{n}"
links = {"preset/datasets/test_datasets/" + ds + "/test_LR": src / "test_LR",
         "preset/datasets/test_datasets/" + ds + "/test_HR": src / "test_HR",
         "preset/datasets/reliability_eval/" + ds + "/hr": src / "test_HR",
         "preset/datasets/reliability_eval/" + ds + "/sr": root / "preset/datasets/output/freqortho/DIV2K/sample00"}
for dst, s in links.items():
    (root / dst).mkdir(parents=True, exist_ok=True)
    for name in names:
        if not (root / dst / name).exists():
            (root / dst / name).symlink_to(s / name)
print(f"{ds}: {len(names)} images")
PY

DATASETS="$DS" bash cluster/tta_reliability.sh

for k in 1 2 3 4 5 6 7; do
    ln -sfn "$PWD/preset/datasets/output/freqortho_tta/$DS/t$k" "preset/datasets/reliability_eval/$DS/tta$k"
done
in_container python view_oracle_probe.py --data_root preset/datasets/reliability_eval --datasets "$DS" \
    --out preset/train_output/view_fusion/oracle_div2k.json
