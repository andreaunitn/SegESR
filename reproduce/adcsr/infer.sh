# AdcSR, the official test.py with local paths (reproduce/adcsr/adcsr_test.py). Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro adcsr bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/AdcSR" \
        "$REPRO_ROOT/reproduce/adcsr/adcsr_test.py" --sd_path "$REPRO_MODELS/stable-diffusion-2-1-base" \
        --weights_dir "$REPRO_MODELS/adcsr" -i "$2" -o "$3"
}
