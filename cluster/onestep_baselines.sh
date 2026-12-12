#!/bin/bash
#SBATCH --job-name=onestep_baselines
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log
#
# FreqOrtho-SR and SegESR on it (test.py), scored with our protocol. Needs cluster/setup_onestep.sh first.
# The other one-step baselines (PiSA-SR, OSEDiff, FiDeSR) still have their cases below, but their code and weights are
# archived in preset/archive/{external,models}: move them back to preset/external and preset/models to run them
# (cluster/setup_fidesr.sh for FiDeSR).
# FiDeSR runs through data_tools/fidesr_test.py (the official script with a choice of prompt): `fidesr` with the
# official empty prompt, `fidesr_ramlr` with RAM tags of the LR, `fidesr_ramhr` with RAM tags of the GT (an oracle).
#   1. the test script (one-step environment) writes to preset/datasets/output/<model>/<dataset>/raw;
#   2. data_tools/collect_sr.py brings the outputs to preset/datasets/output/<model>/<dataset>/sample00, at 4x the
#      LR size (the scripts round it down to a multiple of 8), then raw/ is removed;
#   3. data_tools/metrics.py and data_tools/fine_structure.py.
# A model and dataset whose outputs are all collected already is not generated again; an interrupted generation
# resumes from the images in raw/.
# A MODELS entry <name>=<weights> runs a model with other weights and scores it as <name>: PiSA-SR for a .pkl
# (e.g. a checkpoint of the archived bibandsr/train.py), FreqOrtho-SR for a .pkl of preset/train_output/freqortho_sam/
# (train.py --mode lora), FreqOrtho-SR with the SAM 2 branches for a sam_branches_<step>.pt
# (test.py; the SAM 2 inputs of each dataset are cached in preset/datasets/sam_cache/<dataset>; TEST_ARGS adds flags of
# test.py, e.g. TEST_ARGS="--disable_branch mask"). With SAM_ORACLE=1 the SAM 2 inputs are computed on the GT of each
# dataset instead (test.py --sam_hr_dir, an oracle of the scene structure), cached in sam_cache/<dataset>_hr.
# PiSA-SR and FreqOrtho-SR run in their default one-step mode. With LAMBDA_SEM set, they run instead in the adjustable
# mode, once per value of lambda_sem (lambda_pix = LAMBDA_PIX, default 1), scored as <name>_ls<value>.
#
# Usage (from the repository root):
#   sbatch cluster/onestep_baselines.sh                                    # FreqOrtho-SR on RealSR, DRealSR, DIV2K
#   MODELS=freqortho DATASETS=RealLR200 sbatch cluster/onestep_baselines.sh
#   MODELS=freqortho LAMBDA_SEM="0 0.5 1 1.5" sbatch cluster/onestep_baselines.sh
#   MODELS="freqortho_sam_full=preset/train_output/freqortho_sam/full/checkpoints/sam_branches_4000.pt" sbatch cluster/onestep_baselines.sh
#   MODELS="freqortho_sam_hrmask_hrtest=preset/train_output/freqortho_sam/hrmask/checkpoints/sam_branches_4000.pt" \
#       SAM_ORACLE=1 DATASETS="RealSR DRealSR" sbatch cluster/onestep_baselines.sh
#   MODELS="freqortho_sam_full_nomask=preset/train_output/freqortho_sam/full/checkpoints/sam_branches_3250.pt" \
#       TEST_ARGS="--disable_branch mask" DATASETS=RealSR sbatch cluster/onestep_baselines.sh
# Results: python3 data_tools/results_table.py freqortho freqortho_sam_full; ... --prefix finestruct

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh

read -r -a models <<< "${MODELS:-freqortho}"
read -r -a datasets <<< "${DATASETS:-RealSR DRealSR DIV2K}"
read -r -a lambdas <<< "${LAMBDA_SEM:-}"
ROOT="$PWD"
MODELS_DIR="$ROOT/preset/models"
OUTPUT_DIR="preset/datasets/output"

generate() {   # generate <kind> <weights> <LR dir> <raw output dir> <mode flags...>, all paths absolute
    local kind="$1" weights="$2" lr="$3" out="$4"
    shift 4
    case "$kind" in
        pisasr|freqortho)   # the same test script (FreqOrtho-SR is built on the PiSA-SR code)
            local code="$ROOT/preset/external/PiSA-SR"
            [ "$kind" = freqortho ] && code="$ROOT/preset/external/FreqOrtho-SR"
            in_onestep bash -c 'cd "$0" && exec python test_pisasr.py "$@"' "$code" \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --pretrained_path "$weights" \
                --process_size 512 --upscale 4 "$@" \
                --input_image "$lr" --output_dir "$out" ;;
        osediff)
            in_onestep bash -c 'cd "$0" && exec python test_osediff.py "$@"' "$ROOT/preset/external/OSEDiff" \
                --pretrained_model_name_or_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --osediff_path "$MODELS_DIR/osediff/osediff.pkl" \
                --ram_path "$MODELS_DIR/ram_swin_large_14m.pth" --ram_ft_path "$MODELS_DIR/DAPE.pth" \
                --process_size 512 --upscale 4 \
                -i "$lr" -o "$out" ;;
        fidesr|fidesr_ramlr|fidesr_ramhr)
            local prompt=empty
            [ "$kind" = fidesr_ramlr ] && prompt=ram_lr
            [ "$kind" = fidesr_ramhr ] && prompt=ram_hr
            # Official settings of the FiDeSR README (LF and HF strengths 0.2); the GTs are next to the LRs
            in_onestep bash -c 'cd "$0" && exec python "$@"' "$ROOT/preset/external/FiDeSR" \
                "$ROOT/data_tools/fidesr_test.py" \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --pretrained_path "$MODELS_DIR/fidesr/fidesr.pkl" \
                --ram_path "$MODELS_DIR/ram_swin_large_14m.pth" --hr_dir "$(dirname "$lr")/test_HR" \
                --prompt "$prompt" --process_size 512 --upscale 4 --hf_scale 0.2 --lf_scale 0.2 \
                -i "$lr" -o "$out" ;;
        freqortho_sam)   # SegESR on FreqOrtho-SR (test.py); the SAM 2 inputs are cached per dataset
            local oracle_suffix="" oracle_args=""
            if [ "${SAM_ORACLE:-0}" = 1 ]; then
                oracle_suffix="_hr"
                oracle_args="--sam_hr_dir $(dirname "$lr")/test_HR"
            fi
            # shellcheck disable=SC2086  # oracle_args holds a flag and its value
            in_onestep python test.py \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --pretrained_path "$MODELS_DIR/freqortho/freqortho_sr.pkl" --branches "$weights" \
                --sam_cache "$ROOT/preset/datasets/sam_cache/$dataset$oracle_suffix" $oracle_args \
                --process_size 512 --upscale 4 ${TEST_ARGS:-} -i "$lr" -o "$out" ;;
        *) echo "Unknown model: $kind"; exit 1 ;;
    esac
}

# Runs: "<name> <kind> <weights> <mode flags...>"
runs=()
for spec in "${models[@]}"; do
    name="${spec%%=*}"
    kind="$name"
    weights="$MODELS_DIR/pisasr/pisa_sr.pkl"
    [ "$name" = freqortho ] && weights="$MODELS_DIR/freqortho/freqortho_sr.pkl"
    if [ "$spec" != "$name" ]; then
        weights="$ROOT/${spec#*=}"
        case "$weights" in
            */sam_branches_*.pt) kind=freqortho_sam ;;      # branches of train.py
            */freqortho_sam/*.pkl) kind=freqortho ;;        # FreqOrtho-SR weights of train.py --mode lora
            *) kind=pisasr ;;
        esac
    fi
    if [ "$kind" = osediff ] || [ "${kind#fidesr}" != "$kind" ] || [ "$kind" = freqortho_sam ] || [ ${#lambdas[@]} -eq 0 ]; then
        runs+=("$name $kind $weights --default")
    else
        for value in "${lambdas[@]}"; do
            runs+=("${name}_ls$value $kind $weights --lambda_pix ${LAMBDA_PIX:-1} --lambda_sem $value")
        done
    fi
done

for dataset in "${datasets[@]}"; do
    data_dir="preset/datasets/test_datasets/$dataset"
    for run in "${runs[@]}"; do
        read -r model kind weights mode <<< "$run"
        read -r -a mode <<< "$mode"
        [ "$kind" = osediff ] || [ "${kind#fidesr}" != "$kind" ] || [ "$kind" = freqortho_sam ] && mode=()
        out_dir="$OUTPUT_DIR/$model/$dataset"
        n_lr=$(find "$data_dir/test_LR" -maxdepth 1 -type f | wc -l)
        n_out=0     # find fails on a missing folder, which would end the script (set -e with pipefail)
        if [ -d "$out_dir/sample00" ]; then
            n_out=$(find "$out_dir/sample00" -maxdepth 1 -name "*.png" | wc -l)
        fi
        if [ "$n_out" -eq "$n_lr" ]; then
            echo "## $model on $dataset: outputs already collected"
        else
            echo "## $model on $dataset: generating"
            mkdir -p "$out_dir/raw"
            generate "$kind" "$weights" "$ROOT/$data_dir/test_LR" "$ROOT/$out_dir/raw" "${mode[@]}"
            in_container python data_tools/collect_sr.py --src_dir "$out_dir/raw" \
                --lr_dir "$data_dir/test_LR" --output_dir "$out_dir"
            rm -rf "$out_dir/raw"   # collect_sr.py exits with an error if an output is missing, so raw/ is kept then
        fi
        if [ -d "$data_dir/test_HR" ]; then
            in_container python -W ignore data_tools/metrics.py --sr_dir "$out_dir" --gt_dir "$data_dir/test_HR" \
                --dataset "$dataset" --name "$model"
            in_container python -W ignore data_tools/fine_structure.py --sr_dir "$out_dir" --gt_dir "$data_dir/test_HR" \
                --dataset "$dataset" --name "$model"
        else   # no GT (RealLR200): no-reference metrics only
            in_container python -W ignore data_tools/metrics.py --sr_dir "$out_dir" --dataset "$dataset" --name "$model"
        fi
    done
done
