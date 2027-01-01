# Generation functions shared by cluster/onestep_baselines.sh (scored outputs) and cluster/measure_cost.sh (cost
# per image). Sourced, after cluster/env.sh, with ROOT (repository root) and MODELS_DIR (preset/models) set.
#
#   resolve_model <spec>  -> "<name> <kind> <weights>" for a MODELS entry (<name> or <name>=<weights>)
#   takes_mode <kind>     true for the models with a one-step / adjustable mode flag (PiSA-SR, FreqOrtho-SR)
#   generate <kind> <weights> <LR dir> <raw output dir> <mode flags...>

resolve_model() {
    local spec="$1" name="${1%%=*}" kind weights
    kind="$name"
    weights="$MODELS_DIR/pisasr/pisa_sr.pkl"
    [ "$name" = freqortho ] && weights="$MODELS_DIR/freqortho/freqortho_sr.pkl"
    if [ "$spec" != "$name" ]; then
        weights="$ROOT/${spec#*=}"
        case "$weights" in
            */binary_*.pt) kind=binary ;;                   # binary FreqOrtho-SR of train.py
            */freqortho_sam/*.pkl) kind=freqortho ;;        # FreqOrtho-SR weights of the archived train.py --mode lora
            *) kind=pisasr ;;
        esac
    fi
    echo "$name $kind $weights"
}

takes_mode() {
    local kind="$1"
    ! { [ "$kind" = osediff ] || [ "${kind#fidesr}" != "$kind" ] || [ -f "$ROOT/reproduce/${kind%%_*}/infer.sh" ] ||
        [ "$kind" = binary ]; }
}

checkpoint_base() {   # checkpoint_base <checkpoint of train.py or make_lowbit.py>: its base model
    in_container python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True).get('base', 'freqortho'))" "$1" | tail -n 1
}

generate() {   # generate <kind> <weights> <LR dir> <raw output dir> <mode flags...>, all paths absolute
    local kind="$1" weights="$2" lr="$3" out="$4"
    shift 4
    case "$kind" in
        pisasr|freqortho)   # the same test script (FreqOrtho-SR is built on the PiSA-SR code)
            local code="$ROOT/preset/external/PiSA-SR"
            [ "$kind" = freqortho ] && code="$ROOT/preset/external/FreqOrtho-SR"
            in_onestep bash -c 'cd "$0" && exec python test_pisasr.py "$@"' "$code" \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --pretrained_path "$weights" \
                --process_size 512 --upscale 4 "$@" \
                --input_image "$lr" --output_dir "$out" ;;
        osediff)
            in_onestep bash -c 'cd "$0" && exec python test_osediff.py "$@"' "$ROOT/preset/external/OSEDiff" \
                --pretrained_model_name_or_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --osediff_path "$MODELS_DIR/osediff/osediff.pkl" \
                --ram_path "$MODELS_DIR/ram_swin_large_14m.pth" --ram_ft_path "$MODELS_DIR/DAPE.pth" \
                --process_size 512 --upscale 4 \
                -i "$lr" -o "$out" ;;
        fidesr|fidesr_ramlr|fidesr_ramhr)
            local prompt=empty
            [ "$kind" = fidesr_ramlr ] && prompt=ram_lr
            [ "$kind" = fidesr_ramhr ] && prompt=ram_hr
            # Official settings of the FiDeSR README (LF and HF strengths 0.2); the GTs are next to the LRs
            in_onestep bash -c 'cd "$0" && exec python "$@"' "$ROOT/preset/external/FiDeSR" \
                "$ROOT/data_tools/fidesr_test.py" \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" \
                --pretrained_path "$MODELS_DIR/fidesr/fidesr.pkl" \
                --ram_path "$MODELS_DIR/ram_swin_large_14m.pth" --hr_dir "$(dirname "$lr")/test_HR" \
                --prompt "$prompt" --process_size 512 --upscale 4 --hf_scale 0.2 --lf_scale 0.2 \
                -i "$lr" -o "$out" ;;
        binary)   # binary FreqOrtho-SR, OSEDiff or AdcSR (test.py; the base model is that of the checkpoint)
            local env=in_onestep
            if [ "$(checkpoint_base "$weights")" = adcsr ]; then   # AdcSR needs a recent diffusers: its environment
                source "$ROOT/reproduce/common.sh"
                env="in_repro adcsr_train"
            fi
            $env python test.py \
                --pretrained_model_path "$MODELS_DIR/stable-diffusion-2-1-base" --checkpoint "$weights" \
                --process_size 512 --upscale 4 -i "$lr" -o "$out" ;;
        *)
            local method="${kind%%_*}"
            if [ ! -f "$ROOT/reproduce/$method/infer.sh" ]; then echo "Unknown model: $kind"; exit 1; fi
            source "$ROOT/reproduce/common.sh"
            source "$ROOT/reproduce/$method/infer.sh"
            local todo
            todo="$(repro_todo "$lr" "$out")"
            if [ -n "$(ls -A "$todo")" ]; then repro_generate "$kind" "$todo" "$out"; fi
            rm -rf "$todo" ;;
    esac
}
