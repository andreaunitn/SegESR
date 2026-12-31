# InvSR, one step with the color fix that its README gives to reproduce the RealSR numbers (inference_invsr.py
# --num_steps 1 --color_fix wavelet), SD-Turbo and the noise predictor from preset/models. Sourced by
# cluster/onestep_baselines.sh.
repro_generate() {
    in_repro invsr env HF_HUB_OFFLINE=1 python "$REPRO_ROOT/reproduce/launch.py" --stub albumentations \
        "$REPRO_EXTERNAL/InvSR" inference_invsr.py -i "$2" -o "$3" --num_steps 1 --color_fix wavelet \
        --sd_path "$REPRO_MODELS/sd-turbo-cache" \
        --started_ckpt_path "$REPRO_MODELS/invsr/noise_predictor_sd_turbo_v5.pth"
}
