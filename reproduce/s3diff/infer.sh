# S3Diff, the README inference (wavelet color fix, default tiling) through reproduce/s3diff/s3diff_test.py.
# Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro s3diff env HF_HUB_OFFLINE=1 bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/S3Diff" \
        "$REPRO_ROOT/reproduce/s3diff/s3diff_test.py" -i "$2" -o "$3" --sd_path "$REPRO_MODELS/sd-turbo" \
        --pretrained_path "$REPRO_MODELS/s3diff/s3diff.pkl"
}
