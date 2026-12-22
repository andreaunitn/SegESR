"""
Sensitivity of FreqOrtho-SR to 1-bit weights, cheap test (roadmap: binary-sens).

Question: when the UNet of a one-step SD model is binarized, is the loss of quality concentrated in a few groups of
layers (which a nearly-binary model would keep in full precision, or give a dedicated branch), or spread over the
whole UNet? BiMaCoSR (ICML 2025, on SinSR) loses exactly the generated texture (RealSR: MUSIQ -8.9, FID +30); a binary
one-step SD model is only viable if that loss can be localized.

For each configuration, the weights of one group of layers of the UNet are binarized (segesr/binary.py: alpha * sign(W)
per output channel, weights only), the rest stays as in FreqOrtho-SR. The binarized weights are then retrained briefly
(straight-through estimator on full-precision shadow weights) to match the full-precision model (distillation: MSE
between the UNet outputs of the binarized and of the original model, empty prompt as at inference), on the bicubic LR
inputs of the LSDIR training set.

Groups: by position in the UNet (down0..down3, mid, up0..up3) and by layer type (res: convolutions of the ResNet blocks,
down/upsamplers and their time projections; attn1: self-attention; attn2: cross-attention; ff: feed-forward and the
projections in/out of the transformers); "all": every group at once (the fully binary UNet, as reference); "fp": none.

Measured on RealSR (100) and DRealSR (93), whole 128 px LR images (512 px outputs, no tiling), without the color fix,
VAE latents from the mean (deterministic), before (zero-shot) and after the retraining: LPIPS (AlexNet) and PSNR (Y)
against the full-precision output, LPIPS against the GT, ratio of the energy above 1/8 cycles/pixel (luminance) to
that of the full-precision output (does the binary model stop generating texture?). The outputs after the retraining are
saved for MUSIQ and CLIPIQA (subcommand noref, SegESR environment with pyiqa).

Concentration rule, fixed before the results: d_g = LPIPS against the full-precision output after the retraining, mean of the two
datasets. In each partition (position: 9 groups, type: 4 groups) the groups are sorted by d_g; the most damaging ones
that together reach at least DAMAGE_SHARE of the sum of d_g must hold at most PARAM_SHARE of the binarized parameters, in
at least one of the two partitions. Otherwise the damage is spread over the UNet. At the user's request (14 Dec) this
rule does not close the direction: the binary model is trained and evaluated anyway (train.py); the test says which
groups to keep in full precision.

Usage (from the repository root; on the cluster: cluster/binary/sensitivity.sh, one job per configuration):
    python binary/quick_tests/sensitivity.py run --config up1 --out preset/train_output/binary_sens        (one-step environment)
    python binary/quick_tests/sensitivity.py noref --out preset/train_output/binary_sens --config up1      (SegESR environment)
    python binary/quick_tests/sensitivity.py report --out preset/train_output/binary_sens
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, for segesr and train
from segesr.binary import (POSITION, TYPE, Switch, binarize_layers, build_freqortho, clear_gate_records,
                           group_sizes, selector)

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ["fp"] + POSITION + TYPE + ["all"]
DATASETS = ["RealSR", "DRealSR"]
DAMAGE_SHARE, PARAM_SHARE = 0.5, 0.2
CUTOFF = 1 / 8

def config_selector(config):
    return selector(None if config == "all" else [config])

def build_model(args):
    return build_freqortho(args.weights, args.sd_path)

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
    params, names = ([], []) if args.config == "fp" else binarize_layers(model.unet, config_selector(args.config))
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
        it, start = iter(loader), time.time()
        for step in range(1, args.steps + 1):
            try:
                lq = next(it)
            except StopIteration:
                it = iter(loader)
                lq = next(it)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / args.warmup)
            opt.zero_grad(set_to_none=True)
            # Batches of --batch_size, --grad_accum per step; no gradient checkpointing: the routing of the LoRA
            # experts depends on the data, and a recomputation can take another path (CheckpointError)
            for half in lq.cuda().split(args.batch_size // args.grad_accum):
                with torch.autocast("cuda", dtype=torch.float16):
                    z = encode(model, half)
                    with torch.no_grad():
                        Switch.teacher = True
                        target = unet_pred(model, z, prompt).float()
                        Switch.teacher = False
                    loss = F.mse_loss(unet_pred(model, z.requires_grad_(True), prompt).float(), target)
                scaler.scale(loss / args.grad_accum).backward()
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
    r.add_argument("--grad_accum", type=int, default=2, help="The batch is split in this many backward passes.")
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
