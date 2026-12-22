"""
Internal features of the FreqOrtho-SR UNet for the reliability probe (probe_reliability.py, test v1 of the reliability
maps): the outputs of the four decoder blocks (up_blocks) in the default one-step pass, on the same inputs as the
saved SR outputs (test_pisasr.py of FreqOrtho-SR: x4 bicubic upsampling, process size 512, empty prompt).

Per image, <out_dir>/<stem>.pt = {"up0".."up3": float16 (C, h, w), "psnr": float}: every block output at a resolution
finer than the 16x16-pixel window grid is average-pooled to it (H/16, W/16); coarser ones are kept as they are
(up0: 1280 channels at H/32). "psnr" compares the output regenerated here with the saved one (--sr_dir): the VAE
latent is sampled, so the two differ slightly; the run stops if the median of the first 20 images is below 40 dB
(the saved outputs and their targets would then not belong to these features).

Only inputs that need no latent tiling and no enlargement are supported (all of LSDIR and the test sets: 128x128 LR).

Usage (from the repository root, one-step environment; on the cluster: cluster/reliability_probe.sh):
  python data_tools/unet_features.py -i preset/datasets/train_datasets/LSDIR/lr \
      --sr_dir preset/datasets/train_datasets/LSDIR/sr_freqortho -o preset/datasets/unet_features/LSDIR
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
FREQORTHO_DIR = ROOT / "preset" / "external" / "FreqOrtho-SR"
WINDOW = 16

def pool_to_grid(x, grid):
    """(C, h, w) -> average-pooled to grid (gh, gw) if finer, unchanged otherwise."""

    if x.shape[-2] > grid[0]:
        if x.shape[-2] % grid[0] or x.shape[-1] % grid[1]:
            raise ValueError(f"Features {tuple(x.shape[-2:])} do not pool to the grid {grid}")
        x = F.adaptive_avg_pool2d(x[None].float(), grid)[0]
    return x

def psnr(a, b):
    mse = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-10)))

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input_image", "-i", required=True, help="Folder of PNG LR images.")
    parser.add_argument("--sr_dir", required=True, help="Saved FreqOrtho outputs of the same images.")
    parser.add_argument("--output_dir", "-o", required=True)
    parser.add_argument("--pretrained_model_path", default="preset/models/stable-diffusion-2-1-base")
    parser.add_argument("--pretrained_path", default="preset/models/freqortho/freqortho_sr.pkl")
    parser.add_argument("--process_size", type=int, default=512)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=224)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=1024)
    parser.add_argument("--latent_tiled_size", type=int, default=96)
    parser.add_argument("--latent_tiled_overlap", type=int, default=32)
    parser.add_argument("--mixed_precision", default="fp16")
    args = parser.parse_args(argv)
    args.default, args.lambda_pix, args.lambda_sem = True, 1.0, 1.0
    for name in ("pretrained_model_path", "pretrained_path", "input_image", "sr_dir", "output_dir"):
        setattr(args, name, os.path.abspath(getattr(args, name)))

    os.makedirs(args.output_dir, exist_ok=True)
    names = sorted(glob.glob(f"{args.input_image}/*.png"))
    todo = [n for n in names if not os.path.exists(os.path.join(args.output_dir, Path(n).stem + ".pt"))]
    print(f"{len(names)} images, {len(todo)} to process", flush=True)
    if not todo:
        return

    sys.path.insert(0, str(FREQORTHO_DIR))
    from pisasr import PiSASR_eval
    from src.my_utils.wavelet_color_fix import adain_color_fix

    model = PiSASR_eval(args)
    model.set_eval()
    captured = {}
    for i, block in enumerate(model.unet.up_blocks):
        block.register_forward_hook(lambda m, inp, out, i=i: captured.__setitem__(f"up{i}", out))

    checked = []
    bar = tqdm(todo, desc=f"UNet features {Path(args.output_dir).name}", mininterval=30)
    for name in bar:
        lr = Image.open(name).convert("RGB")
        if min(lr.size) < args.process_size // args.upscale:
            raise SystemExit(f"{name}: inputs enlarged by test_pisasr.py are not supported")
        image = lr.resize((lr.width * args.upscale, lr.height * args.upscale))
        image = image.resize((image.width - image.width % 8, image.height - image.height % 8), Image.LANCZOS)
        if (image.width // 8) * (image.height // 8) > args.latent_tiled_size ** 2:
            raise SystemExit(f"{name}: inputs that need latent tiling are not supported")
        grid = (image.height // WINDOW, image.width // WINDOW)

        captured.clear()
        with torch.no_grad():
            c_t = TF.to_tensor(image).unsqueeze(0).to(model.device) * 2 - 1
            _, output = model(args.default, c_t, prompt="")
        output = transforms.ToPILImage()(torch.clip(output * 0.5 + 0.5, 0, 1)[0].float().cpu())
        output = adain_color_fix(target=output, source=image)
        saved = Image.open(os.path.join(args.sr_dir, os.path.basename(name))).convert("RGB")
        if saved.size != output.size:
            raise SystemExit(f"{name}: saved output {saved.size}, regenerated {output.size}")

        feats = {key: pool_to_grid(captured[key][0], grid).half().cpu() for key in sorted(captured)}
        feats["psnr"] = psnr(output, saved)
        path = os.path.join(args.output_dir, Path(name).stem + ".pt")
        torch.save(feats, path + ".tmp")
        os.replace(path + ".tmp", path)

        checked.append(feats["psnr"])
        if len(checked) == 20 and np.median(checked) < 40:
            raise SystemExit(f"Regenerated outputs differ from the saved ones: median PSNR {np.median(checked):.1f} dB")
        if len(checked) == 1:
            print("Shapes: " + ", ".join(f"{key} {tuple(v.shape)}" for key, v in feats.items() if key != "psnr"),
                  flush=True)
        bar.set_postfix_str(f"PSNR median {np.median(checked):.1f} dB, min {np.min(checked):.1f} dB", refresh=False)
    if checked:
        print(f"PSNR to the saved outputs: median {np.median(checked):.1f} dB, min {np.min(checked):.1f} dB", flush=True)

if __name__ == "__main__":
    main()
