"""
Inference of binary FreqOrtho-SR (train.py), for the evaluation of cluster/onestep_baselines.sh.

The base model is that of the checkpoint (entry base: FreqOrtho-SR, the default, or OSEDiff with merged LoRAs and the
empty prompt, segesr/osediff.py, or AdcSR, segesr/adcsr.py); for OSEDiff everything else is the official
test_osediff.py, which has the same preprocessing and color fix; for AdcSR its official test.py (the LR itself as input,
its own colour correction: run_adcsr). --checkpoint none runs the full-precision base model (--base) through the same code.

The weights of the binarized UNet layers are replaced by alpha * sign of the checkpoint (segesr/binary.py); a low-bit
checkpoint also has 8- or 4-bit weights and quantized inputs, simulated (segesr/lowbit.py). Everything else is test_pisasr.py of FreqOrtho-SR, so that the outputs compare with the `freqortho` baseline: the same
preprocessing (small inputs enlarged to the process size, x4 bicubic upsampling, multiple of 8), the default one-pass
mode, the empty prompt, the latent and VAE tiling and the AdaIN color fix.

Usage (from the repository root, one-step environment; on the cluster: cluster/onestep_baselines.sh, which also
computes the metrics):
  python test.py --checkpoint <run>/checkpoints/binary_30000.pt -i <LR dir> -o <output dir>
"""

import argparse
import glob
import os

import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF

from segesr.binary import BASES, DEFAULT_WEIGHTS, build_model, load_packed
from segesr.lowbit import load_lowbit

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

def run_adcsr(model, args):
    """AdcSR as its official test.py (reproduce/adcsr/adcsr_test.py): the LR itself as input (padded to multiples of
    16), its colour correction (mean and std of the LR), no resizing."""

    import time

    import torch.nn.functional as F

    from segesr.adcsr import color_correct

    names = sorted(glob.glob(f"{args.input_image}/*.png")) if os.path.isdir(args.input_image) else [args.input_image]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"There are {len(names)} images.", flush=True)
    for name in names:
        out_path = os.path.join(args.output_dir, os.path.splitext(os.path.basename(name))[0] + ".png")
        if os.path.exists(out_path):
            continue
        lr = TF.to_tensor(Image.open(name).convert("RGB")).unsqueeze(0).to(next(model.parameters()).device) * 2 - 1
        h, w = lr.shape[-2:]
        ph, pw = (-h) % 16, (-w) % 16
        start = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            sr = model(F.pad(lr, (0, pw, 0, ph), mode="reflect") if ph or pw else lr)[..., :4 * h, :4 * w]
        sr = color_correct(sr.float(), lr)
        transforms.ToPILImage()((sr[0] / 2 + 0.5).clamp(0, 1).cpu()).save(out_path)
        print(f"{os.path.basename(name)}: {time.time() - start:.3f} s", flush=True)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input_image", "-i", required=True, help="An LR image or a folder of PNG LR images.")
    parser.add_argument("--output_dir", "-o", required=True)
    parser.add_argument("--checkpoint", required=True, help="binary_<step>.pt of train.py, binary_<config>.pt of "
                        "binary/make_lowbit.py, or none (the full-precision base model).")
    parser.add_argument("--base", choices=BASES, default=None,
                        help="Base model; by default that of the checkpoint (FreqOrtho-SR for checkpoints without it).")
    parser.add_argument("--pretrained_model_path", default="preset/models/stable-diffusion-2-1-base")
    parser.add_argument("--pretrained_path", default=None, help="Weights of the base model (default: those of the base).")
    parser.add_argument("--process_size", type=int, default=512)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--align_method", choices=["wavelet", "adain", "nofix"], default="adain")
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=224)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=1024)
    parser.add_argument("--latent_tiled_size", type=int, default=96)
    parser.add_argument("--latent_tiled_overlap", type=int, default=32)
    parser.add_argument("--mixed_precision", default="fp16")
    args = parser.parse_args(argv)
    checkpoint = None
    if args.checkpoint != "none":
        args.checkpoint = os.path.abspath(args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        saved = checkpoint.get("base", "freqortho")
        if args.base and args.base != saved:
            raise SystemExit(f"{args.checkpoint} is a checkpoint of {saved}, not of --base {args.base}")
        args.base = saved
    args.base = args.base or "freqortho"
    args.pretrained_path = args.pretrained_path or DEFAULT_WEIGHTS[args.base]
    for name in ("pretrained_model_path", "pretrained_path", "input_image", "output_dir"):
        setattr(args, name, os.path.abspath(getattr(args, name)))

    if args.base == "adcsr":   # fp32 weights, the UNet under fp16 autocast and the decoder in fp32, as in train.py
        model = build_model(args.base, args.pretrained_path, args.pretrained_model_path, mixed_precision="fp32")
    else:
        model = build_model(args.base, args.pretrained_path, args.pretrained_model_path,
                            mixed_precision=args.mixed_precision, vae_encoder_tiled_size=args.vae_encoder_tiled_size,
                            vae_decoder_tiled_size=args.vae_decoder_tiled_size,
                            latent_tiled_size=args.latent_tiled_size, latent_tiled_overlap=args.latent_tiled_overlap)
    if checkpoint is None:
        print(f"full-precision {args.base}", flush=True)
        checkpoint = {"layers": {}}
    else:
        print(f"{load_packed(model.unet, checkpoint)} binary layers from {args.checkpoint} ({args.base})", flush=True)
    quantized = load_lowbit(model.unet, checkpoint)
    if quantized:
        print(f"{len(checkpoint['weights'])} layers with 8- or 4-bit weights, {len(quantized)} with quantized inputs", flush=True)
    if "vae" in checkpoint:   # the tiled VAE calls the same modules: the hooks act on every tile
        print(f"{len(load_lowbit(model.vae, checkpoint['vae']))} VAE layers at low bits", flush=True)
    if args.base == "adcsr":
        return run_adcsr(model, args)
    if args.base == "osediff":   # the same functions in both codes, on the path now
        from my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix
    else:
        from src.my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix

    names = sorted(glob.glob(f"{args.input_image}/*.png")) if os.path.isdir(args.input_image) else [args.input_image]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"There are {len(names)} images.", flush=True)
    for name in names:
        out_path = os.path.join(args.output_dir, os.path.basename(name))
        if os.path.exists(out_path):
            continue
        image, original_size = preprocess(name, args.process_size, args.upscale)
        with torch.no_grad():
            c_t = TF.to_tensor(image).unsqueeze(0).to(model.device) * 2 - 1
            seconds, output = model(True, c_t, prompt="")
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
