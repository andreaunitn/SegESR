# BiMaCoSR, official inference (README: inference_quant.py --config <config> --ckpt <checkpoint>; one step, chop 256 by
# default), in the one-step environment. The script scores its outputs with pyiqa at the end: a stub replaces that
# evaluate module (we score with data_tools/metrics.py), and matplotlib, imported by its quantized UNet for plots only. Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_onestep python "$REPRO_ROOT/reproduce/launch.py" --stub albumentations --stub evaluate --stub pyiqa --stub matplotlib \
        --stub matplotlib.pyplot \
        --path "$REPRO_EXTERNAL/sinsr_deps" "$REPRO_EXTERNAL/BiMaCoSR" inference_quant.py \
        --config "$REPRO_MODELS/bimacosr/bimacosr.yaml" --ckpt "$REPRO_MODELS/bimacosr/bimacosr.pth" \
        --in_path "$2" --out_path "$3"
}
