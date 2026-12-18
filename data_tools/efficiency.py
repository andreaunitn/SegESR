"""
Size of the UNet weights and multiply-accumulates (MACs) of one forward pass, for FreqOrtho-SR and its binary variants.

Writes metrics/Efficienza/results_<model>.json in the format of the other results, so the dashboard shows it as one
more dataset, with the difference from the baseline.

  unet_mb  UNet weights in MB (1e6 bytes): binarized weights 1 bit plus alpha (fp16, one per output channel), every
           other UNet parameter fp16, the FreqOrtho LoRAs (14M parameters, fp16) included. VAE and text encoder excluded.
  gmac     MACs of one UNet pass (512x512 output, 64x64 latent), attention products and LoRAs (all experts) included.
  gmac_fp  of those, the MACs outside the binarized layers (full-precision weights).

The binarization is simulated in this code (fp16 matmuls), so these are theoretical figures, not measured speed.

  python data_tools/efficiency.py freqortho:fp binary_w1:all binary_mix_hr:down0,down1,up2,up3

model:fp = nothing binarized, model:all = every binarizable layer, model:<groups> = all but those groups kept fp.
Runs on CPU (random weights: only the shapes count).
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from segesr.binary import binarizable, selector


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="name:fp | name:all | name:<groups kept fp, comma separated>")
    p.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    p.add_argument("--weights", default="preset/models/freqortho/freqortho_sr.pkl")
    p.add_argument("--size", type=int, default=512, help="output side; the latent is size / 8")
    p.add_argument("--out_dir", default="metrics/Efficienza")
    args = p.parse_args(argv)

    from diffusers import UNet2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(args.sd_path, subfolder="unet")).eval()
    unet.set_attn_processor(AttnProcessor())   # explicit matmuls: the flop counter misses the fused SDPA kernel on CPU
    lora = {k: v for k, v in torch.load(args.weights, map_location="cpu", weights_only=False)["state_dict_unet"].items()
            if "lora_" in k}

    # Output positions of every Linear / Conv2d (tokens or pixels), and the MACs of the whole pass
    positions = {}
    def hook(name):
        def record(module, inputs, output):
            positions[name] = output.numel() // (output.shape[0] * module.weight.shape[0])
        return record
    handles = [m.register_forward_hook(hook(n)) for n, m in unet.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    latent = torch.zeros(1, unet.config.in_channels, args.size // 8, args.size // 8)
    text = torch.zeros(1, 77, unet.config.cross_attention_dim)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        unet(latent, 999, encoder_hidden_states=text)
    for h in handles:
        h.remove()
    total_macs = counter.get_total_flops() / 2
    # LoRA weights act on the positions of the layer they adapt ("<layer>.lora_A.<adapter>.weight")
    lora_macs = sum(v.numel() * positions[k.split(".lora_")[0]] for k, v in lora.items())
    lora_params = sum(v.numel() for v in lora.values())
    unet_params = sum(q.numel() for q in unet.parameters())
    layers = binarizable(unet)

    os.makedirs(args.out_dir, exist_ok=True)
    for spec in args.models:
        name, _, how = spec.partition(":")
        if how == "fp":
            chosen = []
        else:
            select = selector(None, [] if how == "all" else how.split(","))
            chosen = [(n, m) for n, m in layers if select(n)]
        binary_params = sum(m.weight.numel() for _, m in chosen)
        size = (unet_params - binary_params + lora_params) * 2 + sum(m.weight.numel() / 8 + m.weight.shape[0] * 2
                                                                    for _, m in chosen)
        binary_macs = sum(m.weight.numel() * positions[n] for n, m in chosen)
        macs = total_macs + lora_macs
        row = [["unet_mb", size / 1e6], ["gmac", macs / 1e9], ["gmac_fp", (macs - binary_macs) / 1e9]]
        with open(os.path.join(args.out_dir, f"results_{name}.json"), "w") as f:
            json.dump({os.path.basename(os.path.normpath(args.out_dir)): row}, f, indent=1)
        print(f"{name}: {len(chosen)} binary layers, UNet {size / 1e6:.0f} MB, {macs / 1e9:.0f} GMAC, "
              f"{(macs - binary_macs) / 1e9:.0f} GMAC with fp weights", flush=True)


if __name__ == "__main__":
    main()
