# TSD-SR, the official evaluation setting of its README (test/test_tsdsr.py with checkpoint/tsdsr-mse and
# --align_method adain, other arguments at their defaults). Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro sd3 bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/TSD-SR" test/test_tsdsr.py \
        --pretrained_model_name_or_path "$REPRO_MODELS/sd3-medium" -i "$2" -o "$3" \
        --lora_dir "$REPRO_MODELS/tsdsr/checkpoint/tsdsr-mse" --embedding_dir "$REPRO_MODELS/tsdsr/dataset/default" \
        --align_method adain
}
