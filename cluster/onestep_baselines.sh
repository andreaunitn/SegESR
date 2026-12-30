#!/bin/bash
#SBATCH --job-name=onestep_baselines
#SBATCH --partition=department_only
#SBATCH --exclude=node112
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log
#
# FreqOrtho-SR and binary FreqOrtho-SR (test.py), scored with our protocol. Needs cluster/setup_onestep.sh first.
# The other one-step baselines (PiSA-SR, OSEDiff, FiDeSR) still have their cases below, but their code and weights are
# archived in preset/archive/{external,models}: move them back to preset/external and preset/models to run them
# (cluster/setup_fidesr.sh for FiDeSR).
# FiDeSR runs through data_tools/fidesr_test.py (the official script with a choice of prompt): `fidesr` with the
# official empty prompt, `fidesr_ramlr` with RAM tags of the LR, `fidesr_ramhr` with RAM tags of the GT (an oracle).
# PassionSR (quantized OSEDiff, cluster/setup_passionsr.sh) runs through data_tools/passionsr_test.py with its official
# configs: `passionsr_u_w8a8`, `passionsr_u_w6a6` (UNet quantized), `passionsr_uv_w8a8`, `passionsr_uv_w6a6` (UNet and
# VAE), and `passionsr_fp`, OSEDiff in full precision through the same code (a check against `osediff`).
#   1. the test script (one-step environment) writes to preset/datasets/output/<model>/<dataset>/raw;
#   2. data_tools/collect_sr.py brings the outputs to preset/datasets/output/<model>/<dataset>/sample00, at 4x the
#      LR size (the scripts round it down to a multiple of 8), then raw/ is removed;
#   3. data_tools/metrics.py and data_tools/fine_structure.py.
# A model and dataset whose outputs are all collected already is not generated again; an interrupted generation
# resumes from the images in raw/.
# A MODELS entry <name>=<weights> runs a model with other weights and scores it as <name>: PiSA-SR for a .pkl
# (e.g. a checkpoint of the archived bibandsr/train.py), FreqOrtho-SR for a .pkl of preset/train_output/freqortho_sam/
# (train.py --mode lora of the archived SAM 2 direction), binary FreqOrtho-SR for a binary_<step>.pt of train.py (test.py;
# binary OSEDiff for a checkpoint of train.py --base osediff).
# (SegESR on FreqOrtho-SR with the SAM 2 branches ran here through its own test.py: archive/freqortho_sam/, tag
# pre-archive-freqortho-sam.)
# PiSA-SR and FreqOrtho-SR run in their default one-step mode. With LAMBDA_SEM set, they run instead in the adjustable
# mode, once per value of lambda_sem (lambda_pix = LAMBDA_PIX, default 1), scored as <name>_ls<value>.
#
# Usage (from the repository root):
#   sbatch cluster/onestep_baselines.sh                                    # FreqOrtho-SR on RealSR, DRealSR, DIV2K
#   MODELS=freqortho DATASETS=RealLR200 sbatch cluster/onestep_baselines.sh
#   MODELS=freqortho LAMBDA_SEM="0 0.5 1 1.5" sbatch cluster/onestep_baselines.sh
#   MODELS="binary_w1_all=preset/train_output/binary/w1_all/checkpoints/binary_30000.pt" sbatch cluster/onestep_baselines.sh
# Results: python3 data_tools/results_table.py freqortho binary_w1_all; ... --prefix finestruct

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
        passionsr_u_w8a8|passionsr_u_w6a6|passionsr_uv_w8a8|passionsr_uv_w6a6|passionsr_fp)
            local config=scripts/inference/config/saw_sep/U/saw_W8A8.yaml quant=()
            case "$kind" in
                passionsr_u_w6a6) config=scripts/inference/config/saw_sep/U/saw_W6A6.yaml ;;
                passionsr_uv_w8a8) config=scripts/inference/config/saw_sep/UV/saw_U_W8A8_V_W8A8.yaml ;;
                passionsr_uv_w6a6) config=scripts/inference/config/saw_sep/UV/saw_U_W6A6_V_W6A6.yaml ;;
                passionsr_fp) quant=(--no_quant) ;;
            esac
            in_onestep env PYTHONPATH="$ROOT/preset/external/passionsr_deps" \
                bash -c 'cd "$0" && exec python "$@"' "$ROOT/preset/external/PassionSR" \
                "$ROOT/data_tools/passionsr_test.py" --config "$config" "${quant[@]}" \
                --weights_dir "$MODELS_DIR/passionsr" --sd_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                -i "$lr" -o "$out" ;;
        binary)   # binary FreqOrtho-SR or OSEDiff (test.py; the base model is that of the checkpoint)
            in_onestep python test.py \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" --checkpoint "$weights" \
                --process_size 512 --upscale 4 -i "$lr" -o "$out" ;;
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
            */binary_*.pt) kind=binary ;;                   # binary FreqOrtho-SR of train.py
            */freqortho_sam/*.pkl) kind=freqortho ;;        # FreqOrtho-SR weights of the archived train.py --mode lora
            *) kind=pisasr ;;
        esac
    fi
    if [ "$kind" = osediff ] || [ "${kind#fidesr}" != "$kind" ] || [ "${kind#passionsr}" != "$kind" ] || [ "$kind" = binary ] || [ ${#lambdas[@]} -eq 0 ]; then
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
        [ "$kind" = osediff ] || [ "${kind#fidesr}" != "$kind" ] || [ "${kind#passionsr}" != "$kind" ] || [ "$kind" = binary ] && mode=()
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
