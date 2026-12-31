"""
PassionSR (CVPR 2025, post-training quantization of OSEDiff) inference on a folder of LR images, with its official
settings, for the comparison of the binary direction (roadmap node binary-compare).

The official script (preset/external/PassionSR/inference_single.py) reads the images from fixed dataset paths and builds
SD 2.1-base from the original LDM checkpoint v2-1_512-ema-pruned.ckpt, which is no longer on Hugging Face. This script
runs the same model class (OSEDiff_test), resizing and color fix on any folder, and builds SD 2.1-base from our
diffusers UNet and VAE with the official diffusers conversion (convert_diffusers_to_sd.py, reproduce/passionsr/setup.sh).
The text encoder is not built: PassionSR uses a stored empty-prompt embedding. Any UNet or VAE weight missing after the
conversion stops the script.
    --config  one of the official inference configs, relative to the PassionSR folder, e.g.
              scripts/inference/config/saw_sep/U/saw_W8A8.yaml (UNet W8A8), .../UV/saw_U_W6A6_V_W6A6.yaml (UNet and VAE)
    --no_quant  full-precision OSEDiff through the same code: a check of the conversion against our OSEDiff results
It also prints the mean time per image (the quantization is simulated, as in the official code).

It must run from the PassionSR code folder, whose modules import from the working directory, with
preset/external/passionsr_deps on PYTHONPATH:
    cd preset/external/PassionSR && PYTHONPATH=<repo>/preset/external/passionsr_deps python <repo>/reproduce/passionsr/passionsr_test.py \
        --config scripts/inference/config/saw_sep/U/saw_W8A8.yaml --weights_dir <repo>/preset/models/passionsr \
        --sd_path <SD 2.1-base> -i <LR dir> -o <output dir>
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.getcwd())

EXTENSIONS = ("png", "jpg", "jpeg", "bmp", "tiff")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="official inference config, relative to the PassionSR folder")
    parser.add_argument("--weights_dir", required=True, help="the calibrated weights: <dir>/U_W8A8/PTQ/... (README)")
    parser.add_argument("--sd_path", required=True, help="SD 2.1-base in the diffusers format")
    parser.add_argument("--input_image", "-i", required=True, help="an LR image or a folder of them")
    parser.add_argument("--output_dir", "-o", required=True)
    parser.add_argument("--no_quant", action="store_true", help="full-precision OSEDiff (check of the conversion)")
    parser.add_argument("--device", default="cuda:0", help="cpu only for a check of the code on a tiny image")
    return parser.parse_args(argv)

def stub_missing_imports():
    """Modules of the official environment that ours lacks.
    - xformers: PassionSR was calibrated with the xformers attention (MemoryEfficientCrossAttention, the class its
      quantization wraps; without xformers the code takes the vanilla class and the attention quantizers are never
      built). The xformers path runs with memory_efficient_attention computed by torch: every call has 3D inputs
      (batch, tokens, channels), no bias and the default scale, the same as scaled_dot_product_attention.
    - What only the calibration uses, imported at module level: tensorboard (SummaryWriter) and criterions.methods
      (IQA metrics, with skimage, lpips, pyiqa). Empty modules stand in for them; any call of a calibration name
      fails."""
    import importlib.util
    import types

    if importlib.util.find_spec("xformers") is None:
        import diffusers.utils, peft, pytorch_lightning   # their own xformers checks see the real environment
        def memory_efficient_attention(q, k, v, attn_bias=None, op=None):
            assert attn_bias is None and q.dim() == 3
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)
        xformers = types.ModuleType("xformers")
        xformers.ops = types.ModuleType("xformers.ops")
        xformers.ops.memory_efficient_attention = memory_efficient_attention
        sys.modules["xformers"], sys.modules["xformers.ops"] = xformers, xformers.ops
        print("xformers attention computed by torch (scaled_dot_product_attention)", flush=True)

    class CalibrationOnly:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("calibration only: not available in this environment")

    if importlib.util.find_spec("tensorboard") is None:
        module = types.ModuleType("torch.utils.tensorboard")
        module.SummaryWriter = CalibrationOnly
        sys.modules["torch.utils.tensorboard"] = module
    sys.modules["criterions.methods"] = types.ModuleType("criterions.methods")

def patch_lora_merge():
    """The official loaders merge the OSEDiff LoRA into the base weights with get_peft_model(model, a config without
    target modules).merge_and_unload(), which works only with the authors' edited peft (the release raises "Target
    modules set() not found"). The same merge with the released peft: every LoRA layer, innermost first, merges its
    adapters into its base layer and is replaced by it."""
    import ldm.lora.lora_unet_loader as loader
    from peft.tuners.lora import LoraLayer

    def merge_and_unload(model):
        modules = dict(model.named_modules())
        merged = 0
        for name in reversed(list(modules)):
            module = modules[name]
            if not isinstance(module, LoraLayer):
                continue
            module.merge(adapter_names=list(module.lora_A.keys()))
            parent_name, _, child = name.rpartition(".")
            setattr(modules[parent_name] if parent_name else model, child, module.get_base_layer())
            merged += 1
        print(f"LoRA merged into {merged} layers", flush=True)
        return model

    class Merger:
        def __init__(self, model):
            self.model = model

        def merge_and_unload(self):
            return merge_and_unload(self.model)

    get_peft_model = loader.get_peft_model
    loader.get_peft_model = lambda model, config, **kwargs: (
        Merger(model) if not config.target_modules else get_peft_model(model, config, **kwargs))

def list_images(path):
    if not os.path.isdir(path):
        return [path]
    names = set()
    for ext in EXTENSIONS:
        names.update(glob.glob(os.path.join(path, f"*.{ext}")) + glob.glob(os.path.join(path, f"*.{ext.upper()}")))
    return sorted(names)

def sd_loader(sd_path):
    """Replacement of ldm.lora.load_model.load_model_from_config: the LDM model of the config, without the text
    encoder, with the UNet and VAE weights converted from the diffusers ones."""

    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from convert_diffusers_to_sd import convert_unet_state_dict, convert_vae_state_dict
    from ldm.util import instantiate_from_config

    def load(config, ckpt=None, verbose=False):
        config.model.params.cond_stage_config = OmegaConf.create({"target": "torch.nn.Identity"})
        model = instantiate_from_config(config.model)
        unet = convert_unet_state_dict(load_file(os.path.join(sd_path, "unet", "diffusion_pytorch_model.safetensors")))
        vae = convert_vae_state_dict(load_file(os.path.join(sd_path, "vae", "diffusion_pytorch_model.safetensors")))
        state = {**{f"model.diffusion_model.{k}": v for k, v in unet.items()},
                 **{f"first_stage_model.{k}": v for k, v in vae.items()}}
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if k.startswith(("model.diffusion_model.", "first_stage_model."))]
        if missing or unexpected:
            raise SystemExit(f"SD 2.1-base conversion: missing {missing[:10]}, unexpected {unexpected[:10]}")
        print(f"SD 2.1-base from {sd_path}: {len(unet)} UNet and {len(vae)} VAE tensors, none missing", flush=True)
        return model.eval()
    return load

def main(argv=None):
    args = parse_args(argv)
    stub_missing_imports()
    import inference_single as official
    patch_lora_merge()
    from pytorch_lightning import seed_everything
    from my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix

    with open(args.config) as f:
        opt = yaml.safe_load(f)
    opt["device"] = args.device
    # Every checkpoint straight to the device: the official ones are stored on CUDA, and the VAE quantization one is
    # loaded with map_location=storage.cuda("cuda:0"), which torch 2.6 refuses (torch 2.0.1 of the official code took it)
    torch_load = torch.load
    torch.load = lambda *a, **k: torch_load(*a, **{**k, "map_location": args.device})
    opt["basic_config"]["pretrained_model_name_or_path"] = args.sd_path   # the DDIM scheduler only
    quant = opt["quantize_config"]
    quant["quantize"] = not args.no_quant
    for part in ("Unet", "Vae"):
        if part in quant and "quant_ckpt" in quant[part]:
            quant[part]["quant_ckpt"] = os.path.join(args.weights_dir, quant[part]["quant_ckpt"].removeprefix("weights/"))
            if quant["quantize"] and not os.path.exists(quant[part]["quant_ckpt"]):
                raise SystemExit(f"Missing {quant[part]['quant_ckpt']}: run reproduce/passionsr/setup.sh")
    official.load_model_from_config = sd_loader(args.sd_path)

    seed_everything(opt["basic_config"]["seed"])
    model = official.OSEDiff_test(opt).to(opt["device"])
    upscale, process_size = opt["basic_config"]["upscale"], opt["basic_config"]["process_size"]
    align = opt["basic_config"]["align_method"]
    print(f"Config {args.config}, quantized: {quant['quantize']} (UNet only: {quant.get('only_Unet')}), "
          f"color fix: {align}", flush=True)

    names = list_images(args.input_image)
    os.makedirs(args.output_dir, exist_ok=True)
    done = set(os.listdir(args.output_dir))
    print(f"There are {len(names)} images, {len(done & {os.path.basename(n) for n in names})} already done")
    times = []
    for path in names:
        if os.path.basename(path) in done:
            continue
        # The resizing and color fix of the official main()
        image = Image.open(path).convert("RGB")
        width, height = image.size
        resized = False
        if width < process_size // upscale or height < process_size // upscale:
            scale = (process_size // upscale) / min(width, height)
            image = image.resize((int(scale * width), int(scale * height)))
            resized = True
        image = image.resize((image.size[0] * upscale, image.size[1] * upscale))
        image = image.resize((image.width - image.width % 8, image.height - image.height % 8), Image.LANCZOS)
        with torch.no_grad():
            lq = (transforms.ToTensor()(image).unsqueeze(0) * 2 - 1).to(opt["device"])
            torch.cuda.synchronize() if lq.is_cuda else None
            start = time.time()
            output = model(lq)
            torch.cuda.synchronize() if lq.is_cuda else None
            times.append(time.time() - start)
        output = transforms.ToPILImage()(output[0].cpu() * 0.5 + 0.5)
        if align == "adain":
            output = adain_color_fix(target=output, source=image)
        elif align == "wavelet":
            output = wavelet_color_fix(target=output, source=image)
        if resized:
            output = output.resize((int(upscale * width), int(upscale * height)))
        output.save(os.path.join(args.output_dir, os.path.basename(path)))

    if times:
        skip = 3 if len(times) > 3 else 0    # the first images warm the GPU up
        print(f"mean time per image, SR model: {np.mean(times[skip:]):.4f} s")

if __name__ == "__main__":
    main()
