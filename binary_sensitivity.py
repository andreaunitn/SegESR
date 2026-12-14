"""
Sensitivity of FreqOrtho-SR to 1-bit weights, cheap test (roadmap: binary-sens).

Question: when the UNet of a one-step SD model is binarized, is the loss of quality concentrated in a few groups of
layers (which a nearly-binary model would keep in full precision, or give a dedicated branch), or spread over the
whole UNet? BiMaCoSR (ICML 2025, on SinSR) loses exactly the generated texture (RealSR: MUSIQ -8.9, FID +30); a binary
one-step SD model is only viable if that loss can be localized.

For each configuration, the weights of one group of layers of the UNet are binarized, the rest stays as in FreqOrtho-SR:
    W_b = alpha * sign(W),   alpha = mean |W| per output channel (XNOR-Net),
weights only (W1A16: activations in fp16), every nn.Linear and nn.Conv2d of the group except conv_in, conv_out and the
time embedding; the LoRAs of FreqOrtho-SR (14M parameters, rank 4, mixture of experts with frequency gate) and the biases
stay in full precision. The binarized weights are then retrained briefly (straight-through estimator on full-precision
shadow weights) to match the full-precision model (distillation: MSE between the UNet outputs of the binarized and of
the original model, empty prompt as at inference), on the bicubic LR inputs of the LSDIR training set.

Groups: by position in the UNet (down0..down3, mid, up0..up3) and by layer type (res: convolutions of the ResNet blocks,
down/upsamplers and their time projections; attn1: self-attention; attn2: cross-attention; ff: feed-forward and the
projections in/out of the transformers); "all": every group at once (the fully binary UNet, as reference); "fp": none.

Measured on RealSR (100) and DRealSR (93), whole 128 px LR images (512 px outputs, no tiling), without the color fix,
VAE latents from the mean (deterministic), before (zero-shot) and after the retraining: LPIPS (AlexNet) and PSNR (Y)
against the full-precision output, LPIPS against the GT, ratio of the energy above 1/8 cycles/pixel (luminance) to
that of the full-precision output (does the binary model stop generating texture?). The outputs after the retraining are
saved for MUSIQ and CLIPIQA (subcommand noref, SegESR environment with pyiqa).

Kill rule, fixed before the results: d_g = LPIPS against the full-precision output after the retraining, mean of the two
datasets. In each partition (position: 9 groups, type: 4 groups) the groups are sorted by d_g; the most damaging ones
that together reach at least DAMAGE_SHARE of the sum of d_g must hold at most PARAM_SHARE of the binarized parameters, in
at least one of the two partitions. Otherwise the damage is spread over the UNet: kill.

Usage (from the repository root; on the cluster: cluster/binary_sensitivity.sh, one job per configuration):
    python binary_sensitivity.py run --config up1 --out preset/train_output/binary_sens        (one-step environment)
    python binary_sensitivity.py noref --out preset/train_output/binary_sens --config up1      (SegESR environment)
    python binary_sensitivity.py report --out preset/train_output/binary_sens
"""

import argparse
import json
import math
import random
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
FREQORTHO_DIR = ROOT / "preset" / "external" / "FreqOrtho-SR"

POSITION = ["down0", "down1", "down2", "down3", "mid", "up0", "up1", "up2", "up3"]
TYPE = ["res", "attn1", "attn2", "ff"]
CONFIGS = ["fp"] + POSITION + TYPE + ["all"]
DATASETS = ["RealSR", "DRealSR"]
DAMAGE_SHARE, PARAM_SHARE = 0.5, 0.2
CUTOFF = 1 / 8
EXCLUDED = ("conv_in", "conv_out", "time_embedding", "add_embedding")

# --- binarization ------------------------------------------------------------------------------------------------------

def binarize(w):
    """alpha * sign(w) per output channel, with the straight-through gradient (identity) on w."""

    alpha = w.abs().mean(dim=tuple(range(1, w.dim())), keepdim=True)
    return w + (alpha * torch.sign(w) - w).detach()

def position_group(name):
    parts = name.split(".")
    if parts[0] == "mid_block":
        return "mid"
    if parts[0] in ("down_blocks", "up_blocks"):
        return parts[0].split("_")[0] + parts[1]
    return None

def type_group(name):
    if ".attn1." in name:
        return "attn1"
    if ".attn2." in name:
        return "attn2"
    if ".ff." in name or ".proj_in" in name or ".proj_out" in name:
        return "ff"
    if ".resnets." in name or "samplers." in name:
        return "res"
    return None

def binarizable(unet):
    """(name, module) of the Linear and Conv2d layers of the UNet that a configuration can binarize (not the LoRAs)."""

    out = []
    for name, m in unet.named_modules():
        if not isinstance(m, (nn.Linear, nn.Conv2d)) or "lora_" in name or name.startswith(EXCLUDED):
            continue
        if position_group(name) is None or type_group(name) is None:
            raise SystemExit(f"layer without a group: {name}")
        out.append((name, m))
    return out

def in_config(name, config):
    return config == "all" or config in (position_group(name), type_group(name))

class Switch:
    """teacher=True: the selected layers use their original weights (the full-precision model)."""
    teacher = False

def _weight(self):
    return self.w0 if Switch.teacher else binarize(self.weight)

def _linear_forward(self, x):
    return F.linear(x, _weight(self), self.bias)

def _conv2d_forward(self, x):
    return self._conv_forward(x, _weight(self), self.bias)

def binarize_layers(unet, config):
    """Turns the layers of the configuration binary; returns their shadow weights (trainable) and their names."""

    params, names = [], []
    for name, m in binarizable(unet):
        if not in_config(name, config):
            continue
        m.w0 = m.weight.detach().clone().half()
        m.forward = types.MethodType(_linear_forward if isinstance(m, nn.Linear) else _conv2d_forward, m)
        m.weight.requires_grad_(True)
        params.append(m.weight)
        names.append(name)
    return params, names

def group_sizes(unet):
    """Parameters of the binarizable weights per group (of both partitions) and in all."""

    sizes = {g: 0 for g in POSITION + TYPE}
    total = 0
    for name, m in binarizable(unet):
        n = m.weight.numel()
        sizes[position_group(name)] += n
        sizes[type_group(name)] += n
        total += n
    sizes["all"] = total
    return sizes

# --- model and data ----------------------------------------------------------------------------------------------------

def build_model(args):
    sys.path.insert(0, str(FREQORTHO_DIR))   # pisasr.py puts its vendored peft first on the path itself
    from pisasr import PiSASR_eval

    ns = types.SimpleNamespace(
        pretrained_model_path=args.sd_path, pretrained_path=args.weights, mixed_precision="fp32", default=True,
        lambda_pix=1.0, lambda_sem=1.0, vae_encoder_tiled_size=1024, vae_decoder_tiled_size=224,
        latent_tiled_size=96, latent_tiled_overlap=32)
    model = PiSASR_eval(ns)
    model.set_eval()
    if not model.use_mole:
        raise SystemExit("expected the FreqOrtho-SR checkpoint (mixture of LoRA experts)")
    model.unet.set_adapter(["default_encoder_pix", "default_decoder_pix", "default_others_pix",
                            "default_encoder_sem", "default_decoder_sem", "default_others_sem"])
    return model

class Inputs(torch.utils.data.Dataset):
    """The bicubic LR inputs (512 x 512) of the LSDIR training set, in [-1, 1], randomly flipped."""

    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.png"))
        if not self.files:
            raise SystemExit(f"no inputs in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        from torchvision.transforms import functional as TF
        x = TF.to_tensor(Image.open(self.files[i]).convert("RGB")) * 2 - 1
        return x.flip(-1) if random.random() < 0.5 else x

def clear_gate_records(unet):
    """In train mode the mixture-of-experts gates of the LoRAs keep their outputs (for a loss not used here)."""

    for m in unet.modules():
        if hasattr(m, "gate_weights_for_lb"):
            m.gate_weights_for_lb.clear()

def unet_pred(model, latents, prompt):
    return model.unet(latents, model.timesteps1, encoder_hidden_states=prompt.expand(len(latents), -1, -1)).sample

@torch.no_grad()
def encode(model, lq):
    model.set_freq_features_for_lora(model.extract_freq_features(lq))
    return model.vae.encode(lq).latent_dist.mode() * model.vae.config.scaling_factor

@torch.no_grad()
def super_resolve(model, lq, prompt, teacher):
    Switch.teacher = teacher
    with torch.autocast("cuda", dtype=torch.float16):
        z = encode(model, lq)
        pred = unet_pred(model, z, prompt)
        x = model.vae.decode((z - pred) / model.vae.config.scaling_factor).sample
    Switch.teacher = False
    return x.float().clamp(-1, 1)

# --- metrics -----------------------------------------------------------------------------------------------------------

def luma(x):
    """Luminance in [0, 1] of images in [-1, 1] (B, 3, H, W)."""

    x = (x + 1) / 2
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]

def psnr_y(a, b):
    mse = ((luma(a) - luma(b)) ** 2).mean(dim=(-2, -1)).clamp_min(1e-12)
    return 10 * torch.log10(1 / mse)

def hf_energy(x, cutoff=CUTOFF):
    """Energy of the luminance above `cutoff` cycles/pixel, per image."""

    y = luma(x)
    y = y - y.mean(dim=(-2, -1), keepdim=True)
    p = torch.fft.rfft2(y).abs() ** 2
    fy = torch.fft.fftfreq(y.shape[-2], device=y.device)[:, None]
    fx = torch.fft.rfftfreq(y.shape[-1], device=y.device)[None, :]
    return (p * ((fy ** 2 + fx ** 2).sqrt() > cutoff)).sum(dim=(-2, -1))

def test_images(dataset):
    lr = sorted((ROOT / "preset" / "datasets" / "test_datasets" / dataset / "test_LR").glob("*.png"))
    hr = [p.parent.parent / "test_HR" / p.name for p in lr]
    if not lr or not all(p.exists() for p in hr):
        raise SystemExit(f"missing LR/HR pairs of {dataset}")
    return list(zip(lr, hr))

def load(path, size=None):
    from PIL import Image
    from torchvision.transforms import functional as TF
    img = Image.open(path).convert("RGB")
    if size:
        img = img.resize((size, size), Image.BICUBIC)
    return TF.to_tensor(img) * 2 - 1

@torch.no_grad()
def evaluate(model, prompt, net_lpips, save_dir=None, batch=4):
    from torchvision.utils import save_image
    model.unet.eval()
    result = {}
    for dataset in DATASETS:
        pairs = test_images(dataset)
        rows = {"lpips_fp": [], "psnr_fp": [], "lpips_gt": [], "hf_ratio": []}
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            lq = torch.stack([load(lr, 512) for lr, _ in chunk]).cuda()   # x4 bicubic, as test_pisasr.py
            gt = torch.stack([load(hr) for _, hr in chunk]).cuda()
            ref = super_resolve(model, lq, prompt, teacher=True)
            out = super_resolve(model, lq, prompt, teacher=False)
            rows["lpips_fp"] += net_lpips(out, ref).flatten().tolist()
            rows["psnr_fp"] += psnr_y(out, ref).tolist()
            rows["lpips_gt"] += net_lpips(out, gt).flatten().tolist()
            rows["hf_ratio"] += (hf_energy(out) / hf_energy(ref).clamp_min(1e-12)).tolist()
            if save_dir:
                d = Path(save_dir) / dataset
                d.mkdir(parents=True, exist_ok=True)
                for (lr, _), x in zip(chunk, out):
                    save_image((x + 1) / 2, d / lr.name)
        result[dataset] = {k: sum(v) / len(v) for k, v in rows.items()}
        result[dataset]["images"] = len(pairs)
    return result

# --- subcommands -------------------------------------------------------------------------------------------------------

def run(args):
    import lpips

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out) / args.config
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(args)
    with torch.no_grad():
        prompt = model.encode_prompt([""]).float()
    net_lpips = lpips.LPIPS(net="alex").cuda().eval()
    net_lpips.requires_grad_(False)

    sizes = group_sizes(model.unet)
    params, names = ([], []) if args.config == "fp" else binarize_layers(model.unet, args.config)
    result = {"config": args.config, "layers": len(names), "params": sum(p.numel() for p in params),
              "group_sizes": sizes, "settings": {k: v for k, v in vars(args).items() if k != "func"}}
    print(f"{args.config}: {len(names)} layers, {result['params'] / 1e6:.1f}M parameters binarized", flush=True)

    result["zero_shot"] = evaluate(model, prompt, net_lpips)
    print("zero-shot", json.dumps(result["zero_shot"]), flush=True)

    losses = []
    if params and args.steps:
        opt = torch.optim.Adam(params, lr=args.lr, foreach=False)
        scaler = torch.cuda.amp.GradScaler()
        loader = torch.utils.data.DataLoader(Inputs(args.train_dir), batch_size=args.batch_size, shuffle=True,
                                             num_workers=4, drop_last=True, generator=torch.Generator().manual_seed(args.seed))
        model.unet.train()   # only for the gradient checkpointing (no dropout in the SD UNet)
        model.unet.enable_gradient_checkpointing()
        it, start = iter(loader), time.time()
        for step in range(1, args.steps + 1):
            try:
                lq = next(it)
            except StopIteration:
                it = iter(loader)
                lq = next(it)
            lq = lq.cuda()
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / args.warmup)
            with torch.autocast("cuda", dtype=torch.float16):
                z = encode(model, lq)
                with torch.no_grad():
                    Switch.teacher = True
                    target = unet_pred(model, z, prompt).float()
                    Switch.teacher = False
                loss = F.mse_loss(unet_pred(model, z.requires_grad_(True), prompt).float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            clear_gate_records(model.unet)
            losses.append(loss.item())
            if step % 100 == 0:
                print(f"step {step} loss {sum(losses[-100:]) / 100:.5f} ({time.time() - start:.0f}s)", flush=True)
    result["loss"] = [sum(losses[i:i + 100]) / len(losses[i:i + 100]) for i in range(0, len(losses), 100)]

    result["trained"] = evaluate(model, prompt, net_lpips, save_dir=out / "outputs")
    print("trained", json.dumps(result["trained"]), flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))

def noref(args):
    """MUSIQ and CLIPIQA of the saved outputs of a configuration (needs pyiqa)."""

    import pyiqa
    from PIL import Image
    from torchvision.transforms import functional as TF

    out = Path(args.out) / args.config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = {m: pyiqa.create_metric(m, device=device) for m in ("musiq", "clipiqa")}
    scores = {}
    for dataset in DATASETS:
        files = sorted((out / "outputs" / dataset).glob("*.png"))
        vals = {m: [] for m in metrics}
        for f in files:
            x = TF.to_tensor(Image.open(f).convert("RGB"))[None].to(device)
            with torch.no_grad():
                for m, fn in metrics.items():
                    vals[m].append(fn(x).item())
        scores[dataset] = {m: sum(v) / len(v) for m, v in vals.items()}
    (out / "noref.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores))

def concentration(damage, sizes, groups):
    """The most damaging groups that reach DAMAGE_SHARE of the summed damage, and their share of the parameters."""

    order = sorted(groups, key=lambda g: -damage[g])
    total = sum(max(damage[g], 0) for g in groups)
    picked, acc = [], 0.0
    for g in order:
        if total > 0 and acc >= DAMAGE_SHARE * total:
            break
        picked.append(g)
        acc += max(damage[g], 0)
    share = sum(sizes[g] for g in picked) / sum(sizes[g] for g in groups)
    return {"groups": picked, "damage_share": acc / total if total else 0.0, "param_share": share,
            "pass": share <= PARAM_SHARE}

def report(args):
    root = Path(args.out)
    res = {}
    for c in CONFIGS:
        f = root / c / "result.json"
        if f.exists():
            res[c] = json.loads(f.read_text())
            n = root / c / "noref.json"
            res[c]["noref"] = json.loads(n.read_text()) if n.exists() else None
    missing = [c for c in CONFIGS if c not in res]
    sizes = next(iter(res.values()))["group_sizes"] if res else {}

    def mean(c, stage, key):
        return sum(res[c][stage][d][key] for d in DATASETS) / len(DATASETS)

    lines = ["config  Mparams  | zero-shot LPIPS_fp | trained: LPIPS_fp  PSNR_fp  LPIPS_gt  HF_ratio  MUSIQ  CLIPIQA"]
    for c in CONFIGS:
        if c not in res:
            continue
        r = res[c]
        nr = r["noref"]
        q = " ".join(f"{nr[d]['musiq']:.1f}/{nr[d]['clipiqa']:.3f}" for d in DATASETS) if nr else "-"
        lines.append(f"{c:7s} {r['params'] / 1e6:8.1f} | {mean(c, 'zero_shot', 'lpips_fp'):.3f} | "
                     f"{mean(c, 'trained', 'lpips_fp'):.3f} {mean(c, 'trained', 'psnr_fp'):6.2f} "
                     f"{mean(c, 'trained', 'lpips_gt'):.3f} {mean(c, 'trained', 'hf_ratio'):.3f} | {q}")
    summary = {"missing": missing}
    if all(g in res for g in POSITION + TYPE):
        damage = {g: mean(g, "trained", "lpips_fp") for g in POSITION + TYPE}
        summary["position"] = concentration(damage, sizes, POSITION)
        summary["type"] = concentration(damage, sizes, TYPE)
        summary["pass"] = summary["position"]["pass"] or summary["type"]["pass"]
        summary["damage"] = damage
    (root / "report.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    print(json.dumps(summary, indent=1))

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True, choices=CONFIGS)
    r.add_argument("--out", default="preset/train_output/binary_sens")
    r.add_argument("--weights", default="preset/models/freqortho/freqortho_sr.pkl")
    r.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    r.add_argument("--train_dir", default="preset/datasets/train_datasets/LSDIR/sr_bicubic")
    r.add_argument("--steps", type=int, default=2000)
    r.add_argument("--batch_size", type=int, default=2)
    r.add_argument("--lr", type=float, default=5e-5)
    r.add_argument("--warmup", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)
    n = sub.add_parser("noref")
    n.add_argument("--config", required=True, choices=CONFIGS)
    n.add_argument("--out", default="preset/train_output/binary_sens")
    n.set_defaults(func=noref)
    s = sub.add_parser("report")
    s.add_argument("--out", default="preset/train_output/binary_sens")
    s.set_defaults(func=report)
    return p.parse_args(argv)

if __name__ == "__main__":
    a = parse_args()
    a.func(a)
