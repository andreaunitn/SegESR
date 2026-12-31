"""
AdcSR (CVPR 2025: OSEDiff with the VAE encoder, text encoder, cross-attention and time embedding removed, UNet
channels pruned to 75%, VAE decoder halved, then distilled) as a base model of the binary direction (roadmap:
binary-adcsr), with the parts of the FreqOrtho-SR interface that train.py uses.

The network maps the LR image directly to the SR image: LR (128x128 for a 512x512 output, in [-1, 1]) -> pixel
unshuffle by 2 -> pruned SD 2.1 UNet (conv_in to conv_out, 256 channels out) -> mid block and up blocks of the halved
decoder -> SR. The official model is built as in its test.py (preset/external/AdcSR/model.py, the AdcSR environment:
its code needs a recent diffusers) and split into the three parts that train.py needs:

  encode_input(lr)       the UNet input (pixel unshuffle of the LR)
  run_unet(x)            the UNet output, the part that is binarized (unet: the pruned UNet module, whose down_blocks,
                         mid_block and up_blocks keep their SD 2.1 names, so the groups of segesr/binary.py apply)
  decode_output(f)       the SR image from the UNet output (the decoder part)
  decoder_blocks()       the decoder blocks to recompute in the backward pass of the LPIPS

No prompt and no time step: encode_prompt gives a dummy tensor, which run_unet ignores. The official output colour
correction (mean and std of the LR) is test-time post-processing, left out of training and validation for the student
and the full-precision model alike.
"""

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
ADCSR_DIR = ROOT / "preset" / "external" / "AdcSR"
ADCSR_WEIGHTS = ROOT / "preset" / "models" / "adcsr"


class AdcSR(nn.Module):
    """The official AdcSR network split into input / UNet / decoder, with the FreqOrtho-SR attribute names."""

    def __init__(self, net, decoder):
        super().__init__()
        unshuffle, unet, mid = net.body   # official Net: PixelUnshuffle(2), the UNet, the decoder mid block
        if not isinstance(unshuffle, nn.PixelUnshuffle):
            raise SystemExit(f"unexpected AdcSR network: {type(unshuffle).__name__} first")
        self.unshuffle, self.unet = unshuffle, unet
        self.decoder = nn.Sequential(mid, *decoder.up_blocks, decoder.conv_norm_out, decoder.conv_act, decoder.conv_out)
        self.vae = None             # no VAE: train.py uses encode_input / decode_output instead
        self.text_encoder = None

    def encode_prompt(self, prompts):
        return torch.zeros(1, 1, 1, device=next(self.parameters()).device)

    def extract_freq_features(self, img_lq):
        return None

    def set_freq_features_for_lora(self, freq_features=None):
        pass

    def encode_input(self, lr):
        return self.unshuffle(lr)

    def run_unet(self, x):
        return self.unet(x)

    def decode_output(self, features):
        # Always fp32, as the official code: the last up block reaches ~8e4 on a 512 x 512 output, beyond fp16 (6.5e4)
        with torch.autocast(features.device.type, enabled=False):
            dtype = next(self.decoder.parameters()).dtype
            return self.decoder(features.to(dtype))

    def decoder_blocks(self):
        mid, *ups = list(self.decoder)[:5]
        blocks = [mid]
        for b in ups:
            blocks += list(b.resnets) + list(b.upsamplers or [])
        return blocks

    def set_eval(self):
        self.eval()

    def forward(self, lr):
        """SR image in [-1, 1] from an LR image in [-1, 1] whose sides are multiples of 16 (no colour correction)."""
        return self.decode_output(self.run_unet(self.encode_input(lr)))


def color_correct(sr, lr):
    """The official output correction: the mean and std of each channel of the SR set to those of the LR."""
    return (sr - sr.mean(dim=[2, 3], keepdim=True)) / sr.std(dim=[2, 3], keepdim=True) \
        * lr.std(dim=[2, 3], keepdim=True) + lr.mean(dim=[2, 3], keepdim=True)


def build_adcsr(weights, sd_path, mixed_precision="fp32", device="cuda", epoch=200):
    """AdcSR as in its official test.py: SD 2.1-base UNet, the halved decoder, then net_params_<epoch>.pkl of `weights`
    (a folder; default preset/models/adcsr)."""

    if str(ADCSR_DIR) not in sys.path:
        sys.path.insert(0, str(ADCSR_DIR))
    from diffusers import UNet2DConditionModel
    from diffusers.models.autoencoders.vae import Decoder
    from model import Net

    weights = Path(weights or ADCSR_WEIGHTS)
    if weights.is_file():
        weights = weights.parent
    unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet")
    # official checkpoints (trusted, loaded as in the official test.py)
    ckpt = torch.load(weights / "pretrained" / "halfDecoder.ckpt", weights_only=False, map_location="cpu")
    decoder = Decoder(in_channels=4, out_channels=3, up_block_types=["UpDecoderBlock2D"] * 4,
                      block_out_channels=[64, 128, 256, 256], layers_per_block=2, norm_num_groups=32, act_fn="silu",
                      norm_type="group", mid_block_add_attention=True)
    decoder.load_state_dict({k.replace("decoder.", ""): v for k, v in ckpt["state_dict"].items() if "decoder" in k},
                            strict=True)
    net = nn.DataParallel(Net(unet, copy.deepcopy(decoder)))   # the official state dict has the DataParallel prefix
    net.load_state_dict(torch.load(weights / f"net_params_{epoch}.pkl", weights_only=False, map_location="cpu"))
    model = AdcSR(net.module, decoder)
    dtype = torch.float16 if mixed_precision == "fp16" else torch.float32
    model.to(device, dtype=dtype).requires_grad_(False)
    model.set_eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"AdcSR from {weights}: {n / 1e6:.0f}M parameters "
          f"(UNet {sum(p.numel() for p in model.unet.parameters()) / 1e6:.0f}M)", flush=True)
    return model

