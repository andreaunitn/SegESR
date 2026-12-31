#!/bin/bash
#SBATCH --job-name=measure_cost
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log
#
# Cost per image of our models and of the compared methods, with one protocol on one GPU: parameters, GFLOPs, peak GPU
# memory and seconds per image for a 128x128 LR -> 512x512 output (the first DIV2K test LR crops). Each model runs
# through the generate function of cluster/onestep_generate.sh (its official script, as for the scores), three times:
#   1. on 2 images with data_tools/cost_hook (COST_COUNT): parameters of the modules that run, weight storage (a text
#      encoder with the same prompt for both images left out) and FLOPs per image; if the flop counter breaks the
#      script, again without FLOPs;
#   2. on 1 image and 3. on N_IMAGES images (default 11), timed, with the peak memory of PyTorch: seconds per image =
#      (t3 - t2) / (N_IMAGES - 1), so loading and warm-up cancel out.
# data_tools/cost_summary.py writes metrics/Costo/results_<model>.json (the dashboard shows Costo as a dataset).
# A model that fails is reported and skipped; the outputs (in preset/datasets/output/_cost) are removed at the end.
#
# Usage (from the repository root): MODELS="<spec> ..." as in cluster/onestep_baselines.sh, default all below.
# COUNT_ONLY=1: only run 1, replacing the parameters, weight storage and GFLOPs of the existing results (memory and
# time kept).
#   sbatch --comment="code:<rev> run:cost" cluster/measure_cost.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
ROOT="$PWD"
MODELS_DIR="$ROOT/preset/models"
source cluster/onestep_generate.sh

default_models="binary_mix_hr_w8a8_feat_lr1e5_step10k=preset/train_output/binary/mix_hr_w8a8_feat_lr1e5/checkpoints/binary_10000.pt
    freqortho osediff pisasr passionsr_u_w8a8 passionsr_uv_w8a8 passionsr_fp
    sinsr resshift bimacosr adcsr tinysr s3diff invsr diffbir pasd stablesr"
read -r -a models <<< "$(echo ${MODELS:-$default_models})"
n_many="${N_IMAGES:-11}"
work="$ROOT/preset/datasets/output/_cost"
rm -rf "$work"
mkdir -p "$work/lr1" "$work/lr2" "$work/lr$n_many" metrics/Costo
mapfile -t lrs < <(find "$ROOT/preset/datasets/test_datasets/DIV2K/test_LR" -maxdepth 1 -type f | sort | head -n "$n_many")
ln -s "${lrs[0]}" "$work/lr1/"
ln -s "${lrs[0]}" "${lrs[1]}" "$work/lr2/"   # count run: two different images, to tell a fixed prompt from per-image ones
for f in "${lrs[@]}"; do ln -s "$f" "$work/lr$n_many/"; done
export PYTHONPATH="$ROOT/data_tools/cost_hook${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run() {   # run <tag> <LR dir> <kind> <weights> <mode...>: generation in a subshell, prints the seconds it took
    local tag="$1" lr="$2" kind="$3" weights="$4"
    shift 4
    local out="$work/$model/$tag" start
    mkdir -p "$out"
    start=$(date +%s%N)
    ( generate "$kind" "$weights" "$lr" "$out" "$@" ) > "$work/$model/$tag.log" 2>&1 || return 1
    local n_in n_out
    n_in=$(find "$lr" -maxdepth 1 \( -type f -o -type l \) | wc -l)
    n_out=$(find "$out" -type f \( -name "*.png" -o -name "*.jpg" \) | wc -l)
    [ "$n_out" -ge "$n_in" ] || { echo "$tag: $n_out outputs for $n_in images" >&2; return 1; }
    local ns=$(( $(date +%s%N) - start ))   # bash arithmetic: the compute nodes have no bc
    printf "%d.%09d\n" $(( ns / 1000000000 )) $(( ns % 1000000000 ))
}

for spec in "${models[@]}"; do
    read -r model kind weights <<< "$(resolve_model "$spec")"
    mode=()
    takes_mode "$kind" && mode=(--default)
    mkdir -p "$work/$model"
    echo "## $model"
    if ! COST_OUT="$work/$model/count.jsonl" COST_COUNT=1 run count "$work/lr2" "$kind" "$weights" "${mode[@]}" > /dev/null; then
        echo "   flop counter failed (log: tail of count.log below), parameters only"
        tail -n 3 "$work/$model/count.log" | cut -c1-200
        rm -f "$work/$model/count.jsonl"; rm -rf "$work/$model/count"
        if ! COST_OUT="$work/$model/count.jsonl" COST_COUNT=1 COST_NOFLOPS=1 run count "$work/lr2" "$kind" "$weights" \
                "${mode[@]}" > /dev/null; then
            echo "   FAILED"; tail -n 5 "$work/$model/count.log" | cut -c1-200; continue
        fi
    fi
    if [ -n "${COUNT_ONLY:-}" ]; then
        in_container python data_tools/cost_summary.py "$model" --count "$work/$model/count.jsonl" --count_images 2 --count_only ||
            echo "   FAILED: no probe records"
        continue
    fi
    if t_one=$(COST_OUT="$work/$model/one.jsonl" run one "$work/lr1" "$kind" "$weights" "${mode[@]}") &&
       t_many=$(COST_OUT="$work/$model/many.jsonl" run many "$work/lr$n_many" "$kind" "$weights" "${mode[@]}"); then
        if ! { [ -f "$work/$model/count.jsonl" ] && [ -f "$work/$model/many.jsonl" ] &&
               in_container python data_tools/cost_summary.py "$model" --count "$work/$model/count.jsonl" --count_images 2 \
                   --many "$work/$model/many.jsonl" --t_one "$t_one" --t_many "$t_many" --n_many "$n_many"; }; then
            echo "   FAILED: no probe records (a PYTHONPATH that leaves out data_tools/cost_hook?)"
        fi
    else
        echo "   FAILED (timed run)"; tail -n 5 "$work/$model"/*.log | cut -c1-200
    fi
done
rm -rf "$work"
