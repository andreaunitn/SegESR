# SinSR, official one-step inference (README: inference.py --ckpt weights/SinSR_v1.pth --scale 4 --one_step), in the
# one-step environment. inference.py scores its outputs with pyiqa at the end: a stub replaces that evaluate module
# (we score with data_tools/metrics.py). Sourced by cluster/onestep_baselines.sh: repro_generate <model> <LR dir> <output dir>.
repro_generate() {
    in_onestep python "$REPRO_ROOT/reproduce/launch.py" --stub albumentations --stub evaluate --stub pyiqa \
        --path "$REPRO_EXTERNAL/sinsr_deps" \
        "$REPRO_EXTERNAL/SinSR" inference.py -i "$2" -o "$3" --ckpt weights/SinSR_v1.pth --scale 4 --one_step
}
