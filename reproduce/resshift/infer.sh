# ResShift v3 (4 steps), official real-world x4 inference (README: inference_resshift.py --task realsr --scale 4
# --version v3), in the one-step environment. Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_onestep python "$REPRO_ROOT/reproduce/launch.py" --stub albumentations --path "$REPRO_EXTERNAL/sinsr_deps" \
        "$REPRO_EXTERNAL/ResShift" inference_resshift.py -i "$2" -o "$3" --task realsr --scale 4 --version v3
}
