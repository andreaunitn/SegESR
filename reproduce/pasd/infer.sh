# PASD, test_pasd.py at its defaults (20 steps, guidance 9, process size 768, caption prompt from open_clip CoCa,
# wavelet color fix), with --upscale 4 (its default is 1, for restoration without upscaling) and the weights from
# preset/models. Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro pasd env HF_HUB_OFFLINE=1 bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/PASD" \
        "$REPRO_ROOT/reproduce/pasd/pasd_test.py" --pretrained_model_path "$REPRO_MODELS/sd15" \
        --pasd_model_path "$REPRO_MODELS/pasd/pasd/checkpoint-100000" --upscale 4 \
        --image_path "$2" --output_dir "$3"
}
