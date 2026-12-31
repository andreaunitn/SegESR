"""
AdcSR (CVPR 2025, OSEDiff pruned and distilled) on a folder of LR images: the official test.py with local paths.

Same model building, weights and output color correction (mean and std of the LR in pixel space) as the official
test.py. Two changes, neither touching the model: SD 2.1-base, the halved decoder and the AdcSR weights come from
local paths instead of the Hugging Face id and ./weight, and each LR image is padded (reflection) to a multiple of 16
(the network unshuffles by 2 and downsamples 3 times; the official test sets are 128x128 crops), the output cropped back.
Runs from the AdcSR code folder (its modules import from there):
    cd preset/external/AdcSR && python <repo>/reproduce/adcsr/adcsr_test.py --sd_path <SD 2.1-base> \
        --weights_dir <repo>/preset/models/adcsr -i <LR dir> -o <output dir>
"""

import argparse
import copy
import glob
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.getcwd())


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--sd_path", required=True)
    parser.add_argument("--weights_dir", required=True, help="net_params_200.pkl and pretrained/halfDecoder.ckpt")
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("-i", "--input_dir", required=True)
    parser.add_argument("-o", "--output_dir", required=True)
    args = parser.parse_args()

    from diffusers import UNet2DConditionModel
    from diffusers.models.autoencoders.vae import Decoder
    from model import Net

    device = torch.device("cuda")
    unet = UNet2DConditionModel.from_pretrained(args.sd_path, subfolder="unet").to(device)
    ckpt = torch.load(os.path.join(args.weights_dir, "pretrained", "halfDecoder.ckpt"), weights_only=False,
                      map_location="cpu")
    decoder = Decoder(in_channels=4, out_channels=3, up_block_types=["UpDecoderBlock2D"] * 4,
                      block_out_channels=[64, 128, 256, 256], layers_per_block=2, norm_num_groups=32, act_fn="silu",
                      norm_type="group", mid_block_add_attention=True).to(device)
    decoder.load_state_dict({k.replace("decoder.", ""): v for k, v in ckpt["state_dict"].items() if "decoder" in k},
                            strict=True)
    model = torch.nn.DataParallel(Net(unet, copy.deepcopy(decoder)))
    model.load_state_dict(torch.load(os.path.join(args.weights_dir, f"net_params_{args.epoch}.pkl"),
                                     weights_only=False, map_location="cpu"))
    model = torch.nn.Sequential(model.module, *decoder.up_blocks, decoder.conv_norm_out, decoder.conv_act,
                                decoder.conv_out).to(device).eval()

    paths = sorted(p for p in glob.glob(os.path.join(args.input_dir, "*"))
                   if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    os.makedirs(args.output_dir, exist_ok=True)
    with torch.no_grad():
        for i, path in enumerate(paths):
            lr = transforms.ToTensor()(Image.open(path).convert("RGB")).to(device).unsqueeze(0) * 2 - 1
            h, w = lr.shape[-2:]
            ph, pw = (-h) % 16, (-w) % 16
            sr = model(F.pad(lr, (0, pw, 0, ph), mode="reflect") if ph or pw else lr)[..., :4 * h, :4 * w]
            sr = (sr - sr.mean(dim=[2, 3], keepdim=True)) / sr.std(dim=[2, 3], keepdim=True) \
                * lr.std(dim=[2, 3], keepdim=True) + lr.mean(dim=[2, 3], keepdim=True)
            name = os.path.splitext(os.path.basename(path))[0] + ".png"
            transforms.ToPILImage()((sr[0] / 2 + 0.5).clamp(0, 1).cpu()).save(os.path.join(args.output_dir, name))
            print(f"{i + 1}/{len(paths)} {name}", flush=True)


if __name__ == "__main__":
    main()
