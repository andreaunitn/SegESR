"""
1-bit weights in the UNet of FreqOrtho-SR (roadmap: binary).

A binarized layer computes with W_b = alpha * sign(W) (sign(0) = +1), alpha = mean |W| per output channel (XNOR-Net),
weights only: the activations stay in floating point. Every nn.Linear and nn.Conv2d of the UNet can be binarized except
conv_in, conv_out and the time embedding; the LoRAs of FreqOrtho-SR (mixture of experts with frequency gate, 14M
parameters) and the biases stay in full precision. In training the layers keep full-precision shadow weights and the
gradient passes through the binarization unchanged (straight-through estimator); with Switch.teacher set, they compute
with their original weights instead, so one model is both the binary student and the full-precision teacher.

Groups of layers: by position (down0..down3, mid, up0..up3) and by type (res: convolutions of the ResNet blocks,
down/upsamplers and the time projections; attn1: self-attention; attn2: cross-attention; ff: feed-forward and the
projections in/out of the transformers). In a transformer base (TinySR: transformer_blocks.<i>, self-attention and
feed-forward only) the position groups are the blocks block0..block<n-1> (BLOCKS) and the types attn1 and ff; the patch
embedding, the output projection and the adaptive norms stay in full precision, as conv_in and conv_out.

With fixed_signs (calibration), the signs are those of the original weights and only alpha (one per output channel, an
nn.Parameter of the layer) is trained, usually with the LoRAs.

A binary checkpoint holds, per binarized layer, the packed signs (1 bit per weight) and alpha, and the LoRA weights when
they were trained: pack() / load_packed(). The layers can also have low-bit inputs, and 8- or 4-bit weights in place of
1-bit ones: segesr/lowbit.py.

Base models (build_model): FreqOrtho-SR (default), OSEDiff with merged LoRAs (segesr/osediff.py, roadmap:
binary-osediff), AdcSR (segesr/adcsr.py, roadmap: binary-adcsr; LR to SR without VAE) or TinySR (segesr/tinysr.py,
roadmap: binary-tinysr; an MMDiT transformer); denoised() gives the output latents of the one step of the first two.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

ROOT = Path(__file__).resolve().parent.parent
FREQORTHO_DIR = ROOT / "preset" / "external" / "FreqOrtho-SR"

POSITION = ["down0", "down1", "down2", "down3", "mid", "up0", "up1", "up2", "up3"]
BLOCKS = [f"block{i}" for i in range(24)]   # position groups of a transformer base (TinySR: 12 blocks)
TYPE = ["res", "attn1", "attn2", "ff"]
GROUPS = POSITION + TYPE   # of a UNet; a transformer base has BLOCKS + TYPE
EXCLUDED = ("conv_in", "conv_out", "time_embedding", "add_embedding", "pos_embed", "proj_out", "time_text_embed",
            "norm_out")
ALL_ADAPTERS = ["default_encoder_pix", "default_decoder_pix", "default_others_pix",
                "default_encoder_sem", "default_decoder_sem", "default_others_sem"]

def signs(w):
    return torch.where(w >= 0, 1.0, -1.0).to(w.dtype)

def alpha_of(w):
    return w.abs().mean(dim=tuple(range(1, w.dim())), keepdim=True)

def binarize(w):
    """alpha * sign(w) per output channel, with the straight-through gradient (identity) on w."""

    return w + (alpha_of(w) * signs(w) - w).detach()

def position_group(name):
    parts = name.split(".")
    if parts[0] == "mid_block":
        return "mid"
    if parts[0] in ("down_blocks", "up_blocks"):
        return parts[0].split("_")[0] + parts[1]
    if parts[0] == "transformer_blocks" and ".norm1." not in name:   # norm1: the adaptive norm, not binarized
        return f"block{parts[1]}"
    return None

def type_group(name):
    if ".attn1." in name:
        return "attn1"
    if ".attn2." in name:
        return "attn2"
    if name.startswith("transformer_blocks.") and ".attn." in name:   # transformer base: self-attention only
        return "attn1"
    if ".ff." in name or ".proj_in" in name or ".proj_out" in name:
        return "ff"
    if ".resnets." in name or "samplers." in name:
        return "res"
    return None

def binarizable(unet):
    """(name, module) of the Linear and Conv2d layers of the UNet that can be binarized (not the LoRAs)."""

    out = []
    for name, m in unet.named_modules():
        if not isinstance(m, (nn.Linear, nn.Conv2d)) or "lora_" in name or name.startswith(EXCLUDED):
            continue
        if position_group(name) is None or type_group(name) is None:
            raise SystemExit(f"layer without a group: {name}")
        out.append((name, m))
    return out

def selector(binary=None, keep_fp=(), keep_layers=()):
    """A layer is binarized if it is in one of the groups `binary` (None: all), in none of `keep_fp` and not one of the
    layer names `keep_layers` (a plan of binary/auto_precision.py)."""

    keep_fp, keep_layers = set(keep_fp), set(keep_layers)
    def select(name):
        groups = {position_group(name), type_group(name)}
        return (binary is None or bool(groups & set(binary))) and not groups & keep_fp and name not in keep_layers
    return select

def group_sizes(unet):
    """Parameters of the binarizable weights per group (of both partitions) and in all."""

    sizes = {g: 0 for g in POSITION + TYPE}
    total = 0
    for name, m in binarizable(unet):
        n = m.weight.numel()
        sizes[position_group(name)] = sizes.get(position_group(name), 0) + n
        sizes[type_group(name)] += n
        total += n
    sizes["all"] = total
    return sizes

class Switch:
    """teacher=True: the binarized layers compute with their original weights (the full-precision model)."""
    teacher = False

def _weight(self):
    if Switch.teacher:
        return self.w0
    if getattr(self, "low", None) is not None and self.low.w_bits > 1:
        return self.low.weight(self.weight)
    if getattr(self, "alpha", None) is not None:   # fixed signs: only alpha is trained
        return self.alpha * signs(self.w0)
    return binarize(self.weight)

def _input(self, x):
    return x if Switch.teacher or getattr(self, "low", None) is None else self.low.input(x)

def _linear_forward(self, x):
    return F.linear(_input(self, x), _weight(self), self.bias)

def _conv2d_forward(self, x):
    return self._conv_forward(_input(self, x), _weight(self), self.bias)

def binarize_layers(unet, select, fixed_signs=False):
    """Training form: the selected layers compute with binary weights, original weights kept in fp16 (for the teacher
    and the fixed signs). Returns the trainable tensors (the shadow weights, or with fixed_signs the alphas) and the
    layer names."""

    params, names = [], []
    for name, m in binarizable(unet):
        if not select(name):
            continue
        m.w0 = m.weight.detach().clone().half()
        m.forward = types.MethodType(_linear_forward if isinstance(m, nn.Linear) else _conv2d_forward, m)
        if fixed_signs:
            m.alpha = nn.Parameter(alpha_of(m.weight.detach().float()))
            params.append(m.alpha)
        else:
            m.weight.requires_grad_(True)
            params.append(m.weight)
        names.append(name)
    return params, names

def lora_parameters(unet):
    """The LoRA weights of FreqOrtho-SR (lora_A and lora_B of every adapter and expert; not the gates)."""

    return {n: p for n, p in unet.named_parameters() if ".lora_A." in n or ".lora_B." in n}

def pack(unet, names, lora=False):
    """Binary checkpoint of the named layers: packed signs (1 bit per weight) and alpha per output channel; with lora,
    also the LoRA weights (fp16)."""

    modules = dict(unet.named_modules())
    layers = {}
    for name in names:
        m = modules[name]
        if getattr(m, "alpha", None) is not None:
            w, alpha = m.w0.detach().float().cpu(), m.alpha.detach().float().cpu()
        else:
            w = m.weight.detach().float().cpu()
            alpha = alpha_of(w)
        layers[name] = {"shape": list(w.shape), "alpha": alpha.flatten().half(),
                        "bits": torch.from_numpy(np.packbits((w >= 0).numpy().reshape(-1)))}
    out = {"format": "binary-v1", "layers": layers}
    if lora:
        out["lora"] = {n: p.detach().half().cpu() for n, p in lora_parameters(unet).items()}
    return out

def unpack(entry):
    n = int(np.prod(entry["shape"]))
    bits = np.unpackbits(entry["bits"].numpy())[:n].astype(np.float32) * 2 - 1
    w = torch.from_numpy(bits).reshape(entry["shape"])
    return w * entry["alpha"].float().reshape(-1, *[1] * (w.dim() - 1))

def load_packed(unet, checkpoint):
    """Inference form: the weights of the binarized layers are replaced by alpha * sign (no other change)."""

    modules = dict(unet.named_modules())
    with torch.no_grad():
        for name, entry in checkpoint["layers"].items():
            w = modules[name].weight
            w.copy_(unpack(entry).to(w.device, w.dtype))
            modules[name].cost_weight_bits = 1   # storage, read by the cost probe (data_tools/cost_hook)
        if "lora" in checkpoint:
            params = dict(unet.named_parameters())
            for name, value in checkpoint["lora"].items():
                params[name].copy_(value.to(params[name].device, params[name].dtype))
    return len(checkpoint["layers"])

def checkpoint_modules(modules):
    """Recompute these modules in the backward pass instead of keeping their activations (only while gradients
    are on). Safe outside the UNet: the expert routing that broke the UNet recomputation is not there."""
    for m in modules:
        def forward(*a, _f=m.forward, **k):
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_f, *a, use_reentrant=False, **k)
            return _f(*a, **k)
        m.forward = forward


def decoder_blocks(vae):
    """The VAE decoder blocks that hold the 512px activations: the ResNets and upsamplers of each up block,
    and the mid block."""
    dec = vae.decoder
    blocks = [dec.mid_block]
    for b in dec.up_blocks:
        blocks += list(b.resnets) + list(b.upsamplers or [])
    return blocks


def clear_gate_records(unet):
    """In train mode the mixture-of-experts gates of the LoRAs keep their outputs (for a loss not used here)."""

    for m in unet.modules():
        if hasattr(m, "gate_weights_for_lb"):
            m.gate_weights_for_lb.clear()

BASES = ("freqortho", "osediff", "adcsr", "tinysr")
DEFAULT_WEIGHTS = {"freqortho": "preset/models/freqortho/freqortho_sr.pkl", "osediff": "preset/models/osediff/osediff.pkl",
                   "adcsr": "preset/models/adcsr", "tinysr": "preset/models/tinysr/checkpoint"}

def build_model(base, weights, sd_path, mixed_precision="fp32", **kw):
    """The base model with the interface of PiSASR_eval: FreqOrtho-SR, OSEDiff (segesr/osediff.py) or AdcSR
    (segesr/adcsr.py, the parts train.py uses)."""

    if base == "osediff":
        from segesr.osediff import build_osediff
        return build_osediff(weights, sd_path, mixed_precision, **kw)
    if base == "adcsr":   # LR -> SR directly, no VAE (segesr/adcsr.py)
        from segesr.adcsr import build_adcsr
        return build_adcsr(weights, sd_path, mixed_precision, **kw)
    if base == "tinysr":   # MMDiT transformer and tiny VAE (segesr/tinysr.py)
        from segesr.tinysr import build_tinysr
        return build_tinysr(weights, sd_path, mixed_precision, **kw)
    if base != "freqortho":
        raise SystemExit(f"unknown base model: {base}")
    return build_freqortho(weights, sd_path, mixed_precision, **kw)

def denoised(model, z, pred):
    """Output latents of the one step from the LR latents z and the UNet output: z - pred for FreqOrtho-SR, the x0
    prediction of OSEDiff (model.denoise)."""

    step = getattr(model, "denoise", None)
    return z - pred if step is None else step(z, pred)

def build_freqortho(weights, sd_path, mixed_precision="fp32", **kw):
    """FreqOrtho-SR (PiSASR_eval of its code) in its default one-pass mode, every LoRA active."""

    sys.path.insert(0, str(FREQORTHO_DIR))   # pisasr.py puts its vendored peft first on the path itself
    from pisasr import PiSASR_eval

    settings = dict(pretrained_model_path=sd_path, pretrained_path=weights, mixed_precision=mixed_precision,
                    default=True, lambda_pix=1.0, lambda_sem=1.0, vae_encoder_tiled_size=1024,
                    vae_decoder_tiled_size=224, latent_tiled_size=96, latent_tiled_overlap=32)
    settings.update(kw)
    model = PiSASR_eval(types.SimpleNamespace(**settings))
    model.set_eval()
    if not model.use_mole:
        raise SystemExit("expected the FreqOrtho-SR checkpoint (mixture of LoRA experts)")
    model.unet.set_adapter(ALL_ADAPTERS)
    return model
