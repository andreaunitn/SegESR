# Shared helpers of the reproduction scripts (reproduce/<method>/setup.sh and infer.sh). Sourced, not run; needs
# cluster/env.sh (in_container, in_onestep) and the repository root as working directory.

REPRO_ROOT="${REPRO_ROOT:-$PWD}"
REPRO_EXTERNAL="$REPRO_ROOT/preset/external"
REPRO_MODELS="$REPRO_ROOT/preset/models"

# repro_code <name> <github owner/repo> <commit>: official code at a pinned commit in preset/external/<name>
# (GitHub archive: the container has no git). Kept when the commit is already there.
repro_code() {
    local dir="$REPRO_EXTERNAL/$1"
    if [ ! -f "$dir/.commit" ] || [ "$(cat "$dir/.commit")" != "$3" ]; then
        rm -rf "$dir" && mkdir -p "$dir"
        curl -sSfL "https://github.com/$2/archive/$3.tar.gz" | tar -xz -C "$dir" --strip-components=1
        echo "$3" > "$dir/.commit"
    fi
    echo "$1 at $(cat "$dir/.commit")"
}

# repro_venv <name> <pip arguments...>: virtual environment ~/venvs/repro_<name> on the container Python, with its
# packages visible (--system-site-packages); then pip install of the arguments with torch, torchvision and numpy pinned
# to the container versions, so that no package replaces them (numpy 2 breaks the compiled packages of the container;
# numpy is also installed at that version, which undoes a numpy 2 left in the environment). The .done file keeps the
# arguments of the last install: the same arguments skip pip, changed ones install again on the same environment.
repro_venv() {
    local name="$1"; shift
    local venv="$HOME/venvs/repro_$name"
    if [ -f "$venv/.done" ] && [ "$(cat "$venv/.done")" = "numpy-pinned $*" ]; then echo "venv repro_$name ready"; return; fi
    [ -d "$venv" ] || singularity exec "$SEGESR_SIF" python -m venv --system-site-packages "$venv"
    singularity exec "$SEGESR_SIF" bash -c '
        set -euo pipefail
        pins="$(python -c "import torch, torchvision, numpy; print(f\"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\")")"
        source "$0/bin/activate"
        shift
        echo "$pins" > "$VIRTUAL_ENV/constraints.txt"
        pip install -q --upgrade pip
        pip install -q -c "$VIRTUAL_ENV/constraints.txt" "$@" "$(grep ^numpy "$VIRTUAL_ENV/constraints.txt")"
    ' "$venv" _ "$@"
    echo "numpy-pinned $*" > "$venv/.done"
    echo "venv repro_$name installed"
}

# in_repro <name> <command...>: runs a command in the container (with the GPU) with ~/venvs/repro_<name> active
in_repro() {
    local venv="$HOME/venvs/repro_$1"; shift
    singularity exec --nv "$SEGESR_SIF" bash -c 'source "$0/bin/activate" && exec "$@"' "$venv" "$@"
}

# repro_url <url> <file>: download unless the file exists
repro_url() {
    [ -s "$2" ] && return
    mkdir -p "$(dirname "$2")"
    curl -sSfL -o "$2.part" "$1" && mv "$2.part" "$2"
}

# repro_gdrive_file <id> <file> / repro_gdrive_folder <url or id> <dir>: Google Drive (gdown, one-step environment)
repro_gdrive_file() {
    [ -s "$2" ] && return
    mkdir -p "$(dirname "$2")"
    in_onestep gdown -q "https://drive.google.com/uc?id=$1" -O "$2"
}
repro_gdrive_folder() {
    [ -f "$2/.done" ] && return
    mkdir -p "$2"
    local url="$1"
    [[ "$url" == http* ]] || url="https://drive.google.com/drive/folders/$url"
    in_onestep gdown -q --folder "$url" -O "$2"
    touch "$2/.done"
}

# repro_hf <repo id> <dir> [allow patterns...]: Hugging Face snapshot (the token of ~/.cache/huggingface is used for
# gated repositories)
repro_hf() {
    local repo="$1" dir="$2"; shift 2
    [ -f "$dir/.done" ] && return
    in_onestep python - "$repo" "$dir" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, local_dir, patterns = sys.argv[1], sys.argv[2], sys.argv[3:] or None
snapshot_download(repo, local_dir=local_dir, allow_patterns=patterns)
EOF
    touch "$dir/.done"
}

# repro_todo <LR dir> <output dir>: a folder of links to the LR images that have no output yet in <output dir>
# (same stem, any image extension), printed; the method then runs on it, so that an interrupted job resumes.
repro_todo() {
    local lr="$1" out="$2" todo="$2.todo"
    rm -rf "$todo" && mkdir -p "$todo"
    local f stem
    for f in "$lr"/*; do
        stem="$(basename "${f%.*}")"
        compgen -G "$out/$stem.*" > /dev/null || ln -s "$f" "$todo/$(basename "$f")"
    done
    echo "$todo"
}
