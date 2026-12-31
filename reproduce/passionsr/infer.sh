# PassionSR with its official inference configs: passionsr_u_w8a8, passionsr_u_w6a6 (UNet quantized),
# passionsr_uv_w8a8, passionsr_uv_w6a6 (UNet and VAE), and passionsr_fp, OSEDiff in full precision through the same
# code (a check against osediff). Sourced by cluster/onestep_baselines.sh: repro_generate <model> <LR dir> <out dir>.
repro_generate() {
    local config=scripts/inference/config/saw_sep/U/saw_W8A8.yaml quant=()
    case "$1" in
        passionsr_u_w8a8) ;;
        passionsr_u_w6a6) config=scripts/inference/config/saw_sep/U/saw_W6A6.yaml ;;
        passionsr_uv_w8a8) config=scripts/inference/config/saw_sep/UV/saw_U_W8A8_V_W8A8.yaml ;;
        passionsr_uv_w6a6) config=scripts/inference/config/saw_sep/UV/saw_U_W6A6_V_W6A6.yaml ;;
        passionsr_fp) quant=(--no_quant) ;;
        *) echo "Unknown PassionSR model: $1"; return 1 ;;
    esac
    in_onestep env PYTHONPATH="$REPRO_EXTERNAL/passionsr_deps${PYTHONPATH:+:$PYTHONPATH}" \
        bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/PassionSR" \
        "$REPRO_ROOT/reproduce/passionsr/passionsr_test.py" --config "$config" "${quant[@]}" \
        --weights_dir "$REPRO_MODELS/passionsr" --sd_path "$REPRO_MODELS/stable-diffusion-2-1-base" \
        -i "$2" -o "$3"
}
