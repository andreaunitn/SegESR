# StableSR, the README command for images of any size (scripts/sr_val_ddpm_text_T_vqganfin_oldcanvas_tile.py with the
# 512 model, --ddpm_steps 200 --dec_w 0.5 --colorfix_type adain --upscale 4, other arguments at their defaults).
# Its checkpoints hold Lightning objects besides the weights: torch.load runs with weights_only off
# (TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD, the default before torch 2.6). Sourced by cluster/onestep_baselines.sh.
repro_generate() {
    local m="$REPRO_MODELS/stablesr"
    in_repro stablesr env HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python "$REPRO_ROOT/reproduce/launch.py" \
        --path "$REPRO_EXTERNAL/StableSR/scripts" "$REPRO_EXTERNAL/StableSR" \
        scripts/sr_val_ddpm_text_T_vqganfin_oldcanvas_tile.py --config configs/stableSRNew/v2-finetune_text_T_512.yaml \
        --ckpt "$m/stablesr_000117.ckpt" --vqgan_ckpt "$m/vqgan_cfw_00011.ckpt" --init-img "$2" --outdir "$3" \
        --ddpm_steps 200 --dec_w 0.5 --colorfix_type adain --upscale 4
}
