#!/bin/bash
# Quick check of a method's inference code on the login node, without a GPU: runs reproduce/<method>/infer.sh on one
# 64x64 crop of a RealSR LR image. The run is expected to stop where the code first needs CUDA; what this catches is
# everything before it (missing packages, wrong paths, import errors). Prints OK or the error.
# Usage (from the repository root): bash reproduce/smoke.sh <method> [<model name>]
set -uo pipefail
source cluster/env.sh
source reproduce/common.sh
method="$1"; model="${2:-$1}"
tmp="$(mktemp -d)"
in_onestep python -c "
from PIL import Image; import glob
Image.open(sorted(glob.glob('preset/datasets/test_datasets/RealSR/test_LR/*'))[0]).crop((0, 0, 64, 64)).save('$tmp/smoke.png')"
mkdir -p "$tmp/out"
source "reproduce/$method/infer.sh"
( export CUDA_VISIBLE_DEVICES=""; repro_generate "$model" "$tmp" "$tmp/out" ) > "$tmp/log" 2>&1
if grep -qE "ModuleNotFoundError|ImportError|No such file|FileNotFoundError|SyntaxError|unrecognized arguments" "$tmp/log"; then
    echo "$method: ERROR"; grep -E "ModuleNotFoundError|ImportError|No such file|FileNotFoundError|SyntaxError|unrecognized arguments" "$tmp/log" | tail -3
elif ls "$tmp/out"/*.png > /dev/null 2>&1; then
    echo "$method: OK (output written)"
else
    echo "$method: OK up to: $(grep -E "Error|error" "$tmp/log" | grep -v Warning | tail -1 | cut -c1-160)"
fi
rm -rf "$tmp"
