# TinySR, the command of its README with every argument as written there. Note: --is_use_tile=False is parsed by
# type=bool as True (any non-empty string), so the official command runs with the tiled VAE; we keep it as it is.
# Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    local c="$REPRO_MODELS/tinysr/checkpoint"
    in_repro sd3 bash -c 'cd "$0" && exec python "$@"' "$REPRO_EXTERNAL/TinySR" test/test_tinysr.py \
        --pretrained_model_name_or_path="$c/tinybackbone/prune-12-merge-tinysr" --vae_path="$c/vae/separable" \
        --lora_dir="$c/tinysr" --embedding_dir="dataset/default/" --output_dir="$3" --input_dir="$2" \
        --rank=64 --rank_vae=64 --is_use_tile=False --vae_decoder_tiled_size=224 --vae_encoder_tiled_size=1024 \
        --latent_tiled_size=64 --latent_tiled_overlap=8 --device=cuda --seed=42 --upscale=4 --process_size=512 \
        --mixed_precision=fp16 --align_method=adain
}
