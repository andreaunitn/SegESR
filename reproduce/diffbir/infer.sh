# DiffBIR v2, the real-world SR command of its README (inference.py --task sr --upscale 4 --version v2 --sampler
# spaced --steps 50 --captioner none --pos_prompt '' --neg_prompt '...' --cfg_scale 4 --precision fp32), plus the tiled
# VAE encoder and decoder (default tile size): without them the full-size RealSR and DRealSR images (x4 outputs up to
# about 2000x1500) do not fit in 24 GB. Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro diffbir bash -c 'cd "$0" && exec python -u inference.py "$@"' "$REPRO_EXTERNAL/DiffBIR" \
        --task sr --upscale 4 --version v2 --sampler spaced --steps 50 --captioner none --pos_prompt '' \
        --neg_prompt 'low quality, blurry, low-resolution, noisy, unsharp, weird textures' --cfg_scale 4 \
        --input "$2" --output "$3" --device cuda --precision fp32 --vae_encoder_tiled --vae_decoder_tiled
}
