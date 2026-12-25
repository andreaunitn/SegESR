# Shared settings of the SegESR cluster jobs, sourced by the other cluster/*.sh files.
# Not a job: do not submit it with sbatch.
# Every path can be overridden from the environment, e.g. `SEGESR_VENV=~/venvs/other sbatch cluster/fine_structure.sh`.

CONTAINER_IMAGE="${CONTAINER_IMAGE:-docker://pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel}"
SEGESR_SIF="${SEGESR_SIF:-$HOME/containers/pytorch_2.6.0-cuda12.6-cudnn9-devel.sif}"
SEGESR_VENV="${SEGESR_VENV:-$HOME/venvs/segesr}"

# Packages in ~/.local must not shadow the ones of the virtual environment
export PYTHONNOUSERSITE=1

# Write Python output to the job log immediately (it is buffered by default when not printed to a terminal)
export PYTHONUNBUFFERED=1

# Let PyTorch grow memory segments instead of fragmenting the GPU memory (avoids some out-of-memory errors)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Runs a command inside the container (with GPU support), with the SegESR virtual environment active.
in_container() {
    singularity exec --nv "$SEGESR_SIF" bash -c 'source "$0/bin/activate" && exec "$@"' "$SEGESR_VENV" "$@"
}

# The environment of the one-step models (cluster/setup_onestep.sh): newer diffusers and peft, and SAM 2.
# (The archived BiBandSR scripts used ~/venvs/bibandsr: the same packages, without SAM 2.)
ONESTEP_VENV="${ONESTEP_VENV:-$HOME/venvs/onestep}"

# Same as in_container, with the one-step virtual environment active.
in_onestep() {
    singularity exec --nv "$SEGESR_SIF" bash -c 'source "$0/bin/activate" && exec "$@"' "$ONESTEP_VENV" "$@"
}
