# DiffBIR v2, the real-world SR command of its README (inference.py --task sr --upscale 4 --version v2 --sampler
# spaced --steps 50 --captioner none --pos_prompt '' --neg_prompt '...' --cfg_scale 4 --precision fp32), plus the tiled
# VAE encoder and decoder (default tile size): without them the full-size RealSR and DRealSR images (x4 outputs up to
# about 2000x1500) do not fit in 24 GB. Its sampler annotates with torch.Tuple, gone from the container torch:
# reproduce/launch.py --torch-typing restores it; torch.load with weights_only off, the default before torch
# 2.6 (the LDM checkpoint). Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    in_repro diffbir env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u "$REPRO_ROOT/reproduce/launch.py" --torch-typing "$REPRO_EXTERNAL/DiffBIR" inference.py \
        --task sr --upscale 4 --version v2 --sampler spaced --steps 50 --captioner none --pos_prompt '' \
        --neg_prompt 'low quality, blurry, low-resolution, noisy, unsharp, weird textures' --cfg_scale 4 \
        --input "$2" --output "$3" --device cuda --precision fp32 --vae_encoder_tiled --vae_decoder_tiled
}
