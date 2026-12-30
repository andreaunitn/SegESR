"""
Inference of FreqOrtho-SR with the SAM 2 branches (segesr/onestep/sam_branches.py), for the evaluation of
cluster/onestep_baselines.sh.

Everything else is test_pisasr.py of FreqOrtho-SR, so that the outputs compare with the `freqortho` baseline: the same
preprocessing (small inputs enlarged to the process size, x4 bicubic upsampling, multiple of 8), the default one-pass
mode, the empty prompt, the latent and VAE tiling and the AdaIN color fix. The SAM 2 inputs are computed on the image the
model receives (the bicubic-upsampled LR, as for the training data) and cached in --sam_cache, since they do not depend
on the checkpoint; each latent tile reads its part of them. With --sam_hr_dir they are computed instead on the GT image
resized to the model input (an oracle of the scene structure, for diagnosis; use a separate --sam_cache).

Usage (from the repository root, one-step environment; on the cluster: cluster/onestep_baselines.sh, which also
computes the metrics):
  python test.py --branches <run>/checkpoints/sam_branches_4000.pt -i <LR dir> -o <output dir> \
      --sam_cache preset/datasets/sam_cache/RealSR
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent
FREQORTHO_DIR = ROOT / "preset" / "external" / "FreqOrtho-SR"

def build_model(args):
    sys.path.insert(0, str(FREQORTHO_DIR))   # pisasr.py puts its vendored peft first on the path itself
    from pisasr import PiSASR_eval
    from segesr.onestep.sam_branches import load_branches, tile_starts

    class SamPiSASR(PiSASR_eval):
        """PiSASR_eval with the SAM 2 branches on its UNet; `sam_inputs` is set for each image."""

        def __init__(self, args):
            super().__init__(args)
            # The branches stay in float32 (they cast the fp16 features of the UNet themselves)
            self.branches = load_branches(args.branches, self.unet).to(self.device).eval()
            disable_branches(self.branches, args.disable_branch)
            self.branches.attach(self.unet)
            self.sam_inputs = None

        def _run(self, latents, prompt_embeds, default, region=None):
            if getattr(self.branches, "kind", None) == "guide":   # sam_inputs holds the LR feature pyramid
                with self.branches.condition(self.sam_inputs, region):
                    return PiSASR_eval._predict_no_tiling(self, latents, prompt_embeds, default)
            img, mask_map = self.sam_inputs
            with self.branches.condition(img, mask_map, region):
                return PiSASR_eval._predict_no_tiling(self, latents, prompt_embeds, default)

        def _predict_no_tiling(self, encoded_control, prompt_embeds, default):
            return self._run(encoded_control, prompt_embeds, default)

        def _predict_with_tiling(self, encoded_control, prompt_embeds, default, tile_size, tile_overlap):
            # The tiles and their Gaussian weights of FreqOrtho-SR, one tile per UNet call (each with its region)
            _, _, h, w = encoded_control.shape
            tile_size = min(tile_size, h, w)
            weights = self._gaussian_weights(tile_size, tile_size, 1)
            pred = torch.zeros(encoded_control.shape, device=encoded_control.device)
            count = torch.zeros(encoded_control.shape, device=encoded_control.device)
            for y in tile_starts(h, tile_size, tile_overlap):
                for x in tile_starts(w, tile_size, tile_overlap):
                    tile = encoded_control[:, :, y:y + tile_size, x:x + tile_size]
                    region = (y / h, (y + tile_size) / h, x / w, (x + tile_size) / w)
                    out = self._run(tile, prompt_embeds, default, region)
                    pred[:, :, y:y + tile_size, x:x + tile_size] += out * weights
                    count[:, :, y:y + tile_size, x:x + tile_size] += weights
            return pred / count

    model = SamPiSASR(args)
    model.set_eval()
    return model

def disable_branches(branches, names):
    """Turns off trained branches at inference ("image": SICA, "mask": the spatial SMCA), to see what each one does."""

    if getattr(branches, "kind", None) == "guide":
        if names:
            raise SystemExit("--disable_branch is for the SAM 2 branches.")
        return
    for name in names or []:
        if not getattr(branches, f"use_{name}"):
            raise SystemExit(f"The checkpoint has no {name} branch.")
        setattr(branches, f"use_{name}", False)
    if not (branches.use_image or branches.use_mask):
        raise SystemExit("--disable_branch turned off every branch: that is the `freqortho` baseline.")

def preprocess(path, process_size, upscale):
    """test_pisasr.py of FreqOrtho-SR: the model input, and the original LR size if the input was enlarged."""

    image = Image.open(path).convert("RGB")
    width, height = image.size
    resized = width < process_size // upscale or height < process_size // upscale
    if resized:
        scale = (process_size // upscale) / min(width, height)
        image = image.resize((int(scale * width), int(scale * height)))
    image = image.resize((image.size[0] * upscale, image.size[1] * upscale))
    image = image.resize((image.width - image.width % 8, image.height - image.height % 8), Image.LANCZOS)
    return image, ((width, height) if resized else None)

def sam_inputs(image, name, cache_dir, generator_holder, device, dtype, hr_dir=None):
    """The cached SAM 2 inputs of one model input, computed (and cached) on first use. With hr_dir, computed on the GT
    image of the same name resized to the model input instead (oracle)."""

    from segesr.onestep.sam2_inputs import conditions, load_generator

    path = Path(cache_dir) / f"{Path(name).stem}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(saved["size"]) != image.size:
            raise SystemExit(f"{path} was computed on an input of size {tuple(saved['size'])}, not {image.size}")
        img, mask_map = saved["img_embeds"], saved["mask_map"]
    else:
        if generator_holder[0] is None:
            generator_holder[0] = load_generator(device=device)
        source = image
        if hr_dir is not None:
            source = Image.open(Path(hr_dir) / Path(name).name).convert("RGB").resize(image.size, Image.BICUBIC)
        img, mask_map = conditions(source, generator_holder[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"img_embeds": img, "mask_map": mask_map, "size": list(image.size)}, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
    return img.to(device, dtype), mask_map.to(device, dtype)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input_image", "-i", required=True, help="An LR image or a folder of PNG LR images.")
    parser.add_argument("--output_dir", "-o", required=True)
    parser.add_argument("--branches", required=True, help="sam_branches_<step>.pt of train.py.")
    parser.add_argument("--sam_cache", required=True, help="Folder of the cached SAM 2 inputs of this dataset.")
    parser.add_argument("--sam_hr_dir", default=None,
                        help="GT folder: compute the SAM 2 inputs on the GT resized to the model input (oracle diagnosis).")
    parser.add_argument("--pretrained_model_path", default="preset/models/stable-diffusion-2-1-base")
    parser.add_argument("--pretrained_path", default="preset/models/freqortho/freqortho_sr.pkl")
    parser.add_argument("--process_size", type=int, default=512)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--align_method", choices=["wavelet", "adain", "nofix"], default="adain")
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=224)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=1024)
    parser.add_argument("--latent_tiled_size", type=int, default=96)
    parser.add_argument("--latent_tiled_overlap", type=int, default=32)
    parser.add_argument("--mixed_precision", default="fp16")
    parser.add_argument("--disable_branch", action="append", choices=["image", "mask"],
                        help="Turn off a trained branch at inference (a diagnosis): image = SICA, mask = spatial SMCA.")
    args = parser.parse_args(argv)
    # The default one-pass mode of FreqOrtho-SR (the adjustable mode is not supported with the branches)
    args.default, args.lambda_pix, args.lambda_sem = True, 1.0, 1.0
    for name in ("pretrained_model_path", "pretrained_path", "branches", "sam_cache", "input_image", "output_dir"):
        setattr(args, name, os.path.abspath(getattr(args, name)))

    model = build_model(args)
    from src.my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix   # FreqOrtho-SR, on the path now

    names = sorted(glob.glob(f"{args.input_image}/*.png")) if os.path.isdir(args.input_image) else [args.input_image]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"There are {len(names)} images.", flush=True)
    generator = [None]
    for name in names:
        out_path = os.path.join(args.output_dir, os.path.basename(name))
        if os.path.exists(out_path):
            continue
        image, original_size = preprocess(name, args.process_size, args.upscale)
        with torch.no_grad():
            c_t = TF.to_tensor(image).unsqueeze(0).to(model.device) * 2 - 1
            if getattr(model.branches, "kind", None) == "guide":   # the LR guidance branch: no SAM 2 inputs
                model.sam_inputs = model.branches.encode(c_t)
            else:
                model.sam_inputs = sam_inputs(image, name, args.sam_cache, generator, model.device, torch.float32,
                                              args.sam_hr_dir)
            seconds, output = model(args.default, c_t, prompt="")
        output = transforms.ToPILImage()(torch.clip(output * 0.5 + 0.5, 0, 1)[0].float().cpu())
        if args.align_method == "adain":
            output = adain_color_fix(target=output, source=image)
        elif args.align_method == "wavelet":
            output = wavelet_color_fix(target=output, source=image)
        if original_size is not None:
            output = output.resize((args.upscale * original_size[0], args.upscale * original_size[1]))
        output.save(out_path)
        print(f"{os.path.basename(name)}: {seconds:.3f} s", flush=True)

if __name__ == "__main__":
    main()
