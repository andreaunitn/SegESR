"""
Binary FreqOrtho-SR: training of a one-step SD super-resolution model with 1-bit weights in the UNet (roadmap: binary).

--base osediff (roadmap: binary-osediff): the same training on OSEDiff with merged LoRAs and the empty prompt
(segesr/osediff.py) in place of FreqOrtho-SR; the MSE then compares the output latents of the step (the x0 predictions),
not the UNet outputs, so that its weight against the LPIPS is that of FreqOrtho-SR (there the two are the same).

The UNet of FreqOrtho-SR is binarized (segesr/binary.py: alpha * sign(W) per output channel, weights only; every Linear
and Conv2d except conv_in, conv_out and the time embedding, minus the groups of --keep_fp); the LoRAs of FreqOrtho-SR,
the biases, the VAE and the text encoder stay in full precision. --keep_layers <plan> (roadmap: binary-auto) keeps in full
precision the layers a plan of binary/auto_precision.py names, chosen automatically under a memory budget, in place of
or besides the groups of --keep_fp. The binarized layers keep full-precision shadow weights,
initialized from FreqOrtho-SR and trained with the straight-through estimator by distillation from the full-precision
model (the same network with its original weights): MSE between the UNet outputs (--lambda_mse) and, optionally, LPIPS
between the decoded images (--lambda_lpips), on the bicubic LR inputs of the LSDIR training set, with the empty prompt
of inference.

--mode calib (calibration, roadmap: binary-calib): the signs stay those of FreqOrtho-SR and only alpha (one per output
channel) and the LoRA weights are trained; the teacher is then a separate full-precision copy of FreqOrtho-SR (the
LoRAs of the student change).

--lowbit <checkpoint of binary/make_lowbit.py> (roadmap: binary-lowbit): the whole UNet at low bits, starting from a finished
run: 1-bit weights where that run has them, 8- or 4-bit weights in the layers it kept in full precision, inputs at 8 or 4
bits (segesr/lowbit.py; bits and layers are those of the checkpoint). All the weights, the weight steps and the input
ranges are trained; the 1-bit layers start from the shadow weights in the state.pt of that run. A rotation of the inputs
(checkpoint entry rotation) is kept as it is. The VAE quantization of the checkpoint (entry vae: fixed, not trained) is
applied to the student only: the student encodes and decodes with the quantized VAE, the teacher with a full-precision
copy, so the MSE compares the output latents z - pred of the two and the validation compares the whole student with
the full-precision model; it is copied into the saved checkpoints, for test.py.

--base adcsr (roadmap: binary-adcsr): the same training on AdcSR (segesr/adcsr.py, its own environment), which maps the
LR image (lr/ of the data, 128x128) to the SR image without VAE: its pruned UNet is binarized with the same groups, the
MSE compares the UNet outputs (the input of its decoder) and the LPIPS the images of its decoder.
--base tinysr (roadmap: binary-tinysr): the same training on TinySR (segesr/tinysr.py, its own environment), an MMDiT
of 12 transformer blocks with a tiny VAE: the position groups are the blocks block0..block11 (--keep_fp block<i>), the
MSE compares the denoised latents and the LPIPS the decoded images.

--lambda_feat (roadmap: binary-featloss, idea of BinaryDM and BiDM): distillation of the intermediate features too.
The outputs of the four down blocks, the mid block and the four up blocks of the student UNet are compared with those
of the full-precision UNet: squared error divided by the mean square of the full-precision feature (each block counts
the same, whatever its scale), averaged over the nine blocks. With a quantized VAE each UNet works on the latents of
its own VAE, as for the MSE.

--lambda_dm (roadmap: binary-dmloss, idea of DMQuant, OSEDiff and DMD): distribution matching of the output latents
of the step with two score models, SD 2.1 frozen and SD 2.1 with a LoRA trained on the outputs of the student
(segesr/dmloss.py). The two scores share one UNet, on the last visible GPU (with two GPUs: the second one, so that
the student keeps the memory of the first).

--lambda_gan (roadmap: binary-gan, as ADD and the one-step SR methods trained with a GAN): adversarial loss against
real crops (segesr/ganloss.py). A DINOv2 discriminator tells the decoded crops of the LPIPS from real ones: the
ground truth at the same place, or (--gan_real teacher) the full-precision output on the same crop; it aims at the
texture the distillation losses smooth away (the FID gap to the full-precision base).

Validation (every --val_every steps, the last --val_count stems of the data, held out): PSNR and LPIPS against the GT,
LPIPS and PSNR against the full-precision output. Gradient checkpointing is off by default (see --gradient_checkpointing):
batch 1 with 2 accumulated batches per step fits a 24 GB GPU.

Outputs in --output_dir: checkpoints/binary_<step>.pt (the binary weights: packed signs and alpha per layer, read by
test.py), state.pt (resuming), log.jsonl (losses), val.jsonl (validation), config.json, FINISHED. With
--stop_after_minutes the run saves its state and stops in time for the job limit; running the same command again
resumes it.

Usage (from the repository root, one-step environment, one GPU; on the cluster: cluster/onestep_train.sh):
  python train.py --output_dir preset/train_output/binary/w1_all
"""

import argparse
import contextlib
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from segesr.binary import (BASES, BLOCKS, DEFAULT_WEIGHTS, GROUPS, Switch, binarizable, binarize_layers, build_model, checkpoint_modules,
                           clear_gate_records, decoder_blocks, denoised, group_sizes, lora_parameters, pack, selector)
from segesr.lowbit import attach, load_lowbit, load_shadows, pack_lowbit

# Arguments that must not change when a run is resumed
FIXED_ARGS = ["base", "mode", "keep_fp", "keep_layers", "data_dir", "init_weights", "sd_path", "batch_size", "grad_accum", "lr", "warmup_steps", "lambda_mse",
              "lambda_lpips", "lpips_crop", "val_count", "seed", "lowbit", "lambda_feat",
              "lambda_dm", "dm_rank", "dm_lr", "lambda_gan", "gan_lr", "gan_backbone", "gan_real",
              "gan_size"]
# settings added after some runs started: a config.json without them had the default
LATER_ARGS = {"lpips_crop": 0, "lowbit": None, "base": "freqortho", "keep_layers": None, "lambda_feat": 0.0,
              "lambda_dm": 0.0, "dm_rank": 4, "dm_lr": 1e-4, "lambda_gan": 0.0, "gan_lr": 1e-4,
              "gan_backbone": "preset/models/dinov2-small", "gan_real": "gt", "gan_size": 224}

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--mode", choices=["weights", "calib"], default="weights",
                   help="weights: the shadow weights are trained, signs can change (variant 3); calib: fixed signs, "
                        "only alpha and the LoRAs are trained (variant 2).")
    p.add_argument("--keep_fp", nargs="*", default=[], choices=GROUPS + BLOCKS,
                   help="Groups of layers kept in full precision (position: down0..down3, mid, up0..up3; type: res, "
                        "attn1, attn2, ff).")
    p.add_argument("--keep_layers", default=None,
                   help="Plan file of binary/auto_precision.py: the layers it names stay in full precision.")
    p.add_argument("--lowbit", default=None,
                   help="Low-bit checkpoint of binary/make_lowbit.py to start from; its layers replace --keep_fp.")
    p.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    p.add_argument("--base", choices=BASES, default="freqortho", help="Base model: FreqOrtho-SR, OSEDiff (merged LoRAs) or AdcSR (its environment).")
    p.add_argument("--init_weights", default=None, help="Weights of the base model (default: those of --base).")
    p.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    p.add_argument("--max_steps", type=int, default=30000, help="Optimizer steps.")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=2, help="Batches per optimizer step (effective batch: their product).")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--lambda_mse", type=float, default=1.0, help="MSE between the UNet outputs of student and teacher.")
    p.add_argument("--lambda_lpips", type=float, default=0.0,
                   help="LPIPS between the decoded images of student and teacher (decodes in training: more memory).")
    p.add_argument("--lambda_feat", type=float, default=0.0,
                   help="Distance between the block outputs of the student and full-precision UNets (binary-featloss).")
    p.add_argument("--lambda_dm", type=float, default=0.0,
                   help="Distribution matching of the outputs with SD 2.1 scores (binary-dmloss, segesr/dmloss.py).")
    p.add_argument("--dm_rank", type=int, default=4, help="Rank of the LoRA of the fake score.")
    p.add_argument("--dm_lr", type=float, default=1e-4, help="Learning rate of the LoRA of the fake score.")
    p.add_argument("--lambda_gan", type=float, default=0.0,
                   help="Adversarial loss against ground-truth crops, DINOv2 discriminator (binary-gan, segesr/ganloss.py); "
                        "needs --lambda_lpips and --lpips_crop (it judges the same decoded crops).")
    p.add_argument("--gan_lr", type=float, default=1e-4, help="Learning rate of the discriminator heads.")
    p.add_argument("--gan_backbone", default="preset/models/dinov2-small", help="DINOv2 of the discriminator.")
    p.add_argument("--gan_real", choices=["gt", "teacher"], default="gt",
                   help="Real crops of the discriminator: the ground truth, or the full-precision output (the same crop).")
    p.add_argument("--gan_size", type=int, default=224, help="Side the crops are resized to for DINOv2 (multiple of 14).")
    p.add_argument("--lpips_crop", type=int, default=0,
                   help="LPIPS on a random square of this many latent pixels (x8 image pixels), decoded alone; 0: whole image.")
    p.add_argument("--val_count", type=int, default=64, help="Last stems of the data, held out for validation.")
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--stop_after_minutes", type=float, default=None,
                   help="Save the state and stop after this time (resume by running the same command again).")
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False,
                   help="Recompute the UNet activations in the backward pass. Off by default: the routing of the LoRA "
                        "experts of FreqOrtho-SR depends on the data, and the recomputation can take another path "
                        "(torch.utils.checkpoint.CheckpointError).")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)
    if args.lowbit and (args.keep_fp or args.keep_layers or args.mode != "weights"):
        p.error("--lowbit goes with --mode weights and without --keep_fp / --keep_layers: the layers are those of the checkpoint")
    if args.base != "freqortho" and args.mode != "weights":
        p.error("--mode calib trains the LoRAs of FreqOrtho-SR: --base freqortho only")
    if args.base == "adcsr" and (args.lambda_dm > 0 or args.gradient_checkpointing):
        p.error("--base adcsr: no --lambda_dm (SD scores of latents; AdcSR has none) and no --gradient_checkpointing "
                "(its UNet passes the skip connections through a module-level list)")
    if args.base == "tinysr" and (args.lambda_dm > 0 or args.gradient_checkpointing or args.lambda_feat > 0):
        p.error("--base tinysr: no --lambda_dm (SD 2.1 scores; TinySR has SD3 latents), no --gradient_checkpointing and "
                "no --lambda_feat (written for the UNet blocks) yet")
    if args.gan_size % 14:
        p.error("--gan_size: a multiple of 14 (the DINOv2 patch)")
    if args.lambda_gan > 0 and (args.lambda_lpips <= 0 or args.lpips_crop <= 0):
        p.error("--lambda_gan judges the decoded crops of the LPIPS: needs --lambda_lpips > 0 and --lpips_crop > 0")
    args.init_weights = args.init_weights or DEFAULT_WEIGHTS[args.base]
    return args

def load_plan(path, base):
    """Layer names of a plan of binary/auto_precision.py, checked against the base and the UNet."""

    plan = json.loads(Path(path).read_text())
    if plan.get("base", base) != base:
        raise SystemExit(f"{path} is a plan for {plan['base']}, not for --base {base}")
    return plan["keep"]

# ---------------------------------------------------------------- data

def stems(data_dir):
    root = Path(data_dir)
    found = sorted(p.stem for p in (root / "gt").glob("*.png"))
    missing = [s for s in found if not (root / "sr_bicubic" / f"{s}.png").exists()]
    if not found or missing:
        raise SystemExit(f"{root}: {len(found)} GT images, {len(missing)} without sr_bicubic/, e.g. {missing[:3]}")
    return found

class PairedSet(torch.utils.data.Dataset):
    """Bicubic LR input (512 x 512; with lq_dir="lr" the LR itself, 128 x 128) and GT, in [-1, 1]."""

    def __init__(self, data_dir, names, flip=False, lq_dir="sr_bicubic"):
        self.root, self.names, self.flip, self.lq_dir = Path(data_dir), names, flip, lq_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        lq = TF.to_tensor(Image.open(self.root / self.lq_dir / f"{name}.png").convert("RGB")) * 2 - 1
        gt = TF.to_tensor(Image.open(self.root / "gt" / f"{name}.png").convert("RGB")) * 2 - 1
        if self.flip and random.random() < 0.5:
            lq, gt = lq.flip(-1), gt.flip(-1)
        return {"lq": lq, "gt": gt}

def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)

def batches(dataset, args, start_step):
    """Endless batches; the order depends on the seed and on the step the run (re)starts from."""

    epoch = 0
    while True:
        g = torch.Generator().manual_seed(args.seed * 100003 + start_step * 7 + epoch)
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                             num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)
        yield from loader
        epoch += 1

# ---------------------------------------------------------------- model

def vae_latents(vae, lq):
    return vae.encode(lq).latent_dist.mode() * vae.config.scaling_factor

def encode(model, lq, teacher=None):
    with torch.no_grad():
        if hasattr(model, "encode_input"):   # AdcSR: the UNet input from the LR, no VAE
            return model.encode_input(lq)
        features = model.extract_freq_features(lq)
        model.set_freq_features_for_lora(features)
        if teacher is not None:
            teacher.set_freq_features_for_lora(features)
        return vae_latents(model.vae, lq)

@torch.no_grad()
def teacher_latents(z, lq, vae_fp=None):
    """Latents of the teacher: those of the student, or of the full-precision VAE when the student VAE is quantized."""
    return z if vae_fp is None else vae_latents(vae_fp, lq)

def unet_pred(model, latents, prompt):
    if hasattr(model, "run_unet"):   # AdcSR: no prompt, no time step
        return model.run_unet(latents)
    return model.unet(latents, model.timesteps1, encoder_hidden_states=prompt.expand(len(latents), -1, -1)).sample

@torch.no_grad()
def teacher_pred(model, teacher, latents, prompt):
    """UNet output of the full-precision model: the separate copy, or the student with its original weights."""

    if teacher is not None:
        return unet_pred(teacher, latents, prompt)
    Switch.teacher = True
    try:
        return unet_pred(model, latents, prompt)
    finally:
        Switch.teacher = False

def decode(model, z, pred, vae=None):
    if hasattr(model, "decode_output"):   # AdcSR: its decoder maps the UNet output to the image
        return model.decode_output(pred).clamp(-1, 1)
    vae = vae or model.vae
    return vae.decode(denoised(model, z, pred) / vae.config.scaling_factor).sample.clamp(-1, 1)

class FeatureTap:
    """Outputs of the down blocks (their hidden state), the mid block and the up blocks of a UNet, kept while recording."""

    def __init__(self, unet):
        self.on, self.feats = False, []
        for m in [*unet.down_blocks, unet.mid_block, *unet.up_blocks]:
            m.register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        if self.on:
            self.feats.append(output[0] if isinstance(output, tuple) else output)

    @contextlib.contextmanager
    def record(self):
        self.feats, self.on = [], True
        try:
            yield self.feats
        finally:
            self.on = False

def feature_loss(student, teacher):
    """Mean over the blocks of the squared error divided by the mean square of the full-precision feature."""

    if len(student) != len(teacher) or not student:
        raise RuntimeError(f"{len(student)} student and {len(teacher)} teacher features")
    terms = [F.mse_loss(s.float(), t.float()) / t.float().pow(2).mean().clamp_min(1e-8) for s, t in zip(student, teacher)]
    return torch.stack(terms).mean()

def random_crop(size, *latents, origin=None):
    """The same random size x size square of each latent; all of them when size is 0 or not smaller. With origin (a
    list), the top-left corner (i, j) is appended to it (None without a crop)."""
    h, w = latents[0].shape[-2:]
    if size <= 0 or size >= min(h, w):
        if origin is not None:
            origin.append(None)
        return latents
    i, j = torch.randint(h - size + 1, ()).item(), torch.randint(w - size + 1, ()).item()
    if origin is not None:
        origin.append((i, j))
    return tuple(t[..., i:i + size, j:j + size] for t in latents)

def compute_losses(model, teacher, prompt, net_lpips, lq, args, vae_fp=None, taps=None, dm=None, gan=None, gt=None):
    """taps (with --lambda_feat): FeatureTap of the student UNet and of the full-precision one (the same object when
    the teacher is the student with its original weights). dm (with --lambda_dm): segesr.dmloss.DistributionMatching;
    it keeps the outputs for its fake-score step (dm.update_fake, after the backward pass). gan (with --lambda_gan):
    segesr.ganloss.Adversarial, on the decoded crop of the LPIPS against the ground truth gt at the same place; it keeps
    both for its discriminator step (gan.update, after the backward pass)."""

    tap_s, tap_t = taps or (None, None)
    with torch.autocast("cuda", dtype=torch.float16):
        z = encode(model, lq, teacher)
        zt = teacher_latents(z, lq, vae_fp)
        with tap_t.record() if tap_t else contextlib.nullcontext() as feats_t:
            target = teacher_pred(model, teacher, zt, prompt)
        with tap_s.record() if tap_s else contextlib.nullcontext() as feats_s:
            pred = unet_pred(model, z.requires_grad_(True), prompt)
        if vae_fp is None and not hasattr(model, "denoise"):   # FreqOrtho-SR, same latents: the outputs differ by pred
            mse = F.mse_loss(pred.float(), target.float())
        else:   # different latents, or OSEDiff (output = x0 prediction): compare the output latents
            mse = F.mse_loss(denoised(model, z, pred).float(), denoised(model, zt, target).float())
        total, parts = args.lambda_mse * mse, {"mse": mse.item()}
        if tap_s:
            feat = feature_loss(feats_s, feats_t)
            total = total + args.lambda_feat * feat
            parts["feat"] = feat.item()
        if dm is not None:
            lossdm = dm.loss(denoised(model, z, pred), prompt)
            total = total + args.lambda_dm * lossdm
            parts["dm"] = lossdm.item()
        if args.lambda_lpips > 0:
            origin = []
            zc, pc, ztc, tc = random_crop(args.lpips_crop, z, pred, zt, target, origin=origin)
            x = decode(model, zc, pc).float()
            with torch.no_grad():
                ref = decode(model, ztc, tc, vae_fp).float()
    if args.lambda_lpips > 0:
        with torch.autocast("cuda", enabled=False):
            lp = net_lpips(x, ref).mean()
        total = total + args.lambda_lpips * lp
        parts["lpips"] = lp.item()
    if gan is not None:
        if args.gan_real == "teacher":   # the full-precision output on the same crop, decoded the same way
            real = ref
        else:
            (i, j), k = origin[0], x.shape[-1] // zc.shape[-1]   # image pixels per latent pixel
            real = gt[..., i * k:i * k + x.shape[-2], j * k:j * k + x.shape[-1]]
        adv = gan.loss(x, real)
        total = total + args.lambda_gan * adv
        parts["gan"] = adv.item()
    return total, parts

def psnr(mse):
    return 10 * math.log10(4.0 / max(mse, 1e-12))   # images in [-1, 1]: peak-to-peak 2

@torch.no_grad()
def validate(model, teacher, prompt, net_lpips, val_set, batch=4, vae_fp=None):
    model.unet.eval()
    sums = {"mse": 0.0, "lpips": 0.0, "mse_fp": 0.0, "lpips_fp": 0.0}
    for i in range(0, len(val_set), batch):
        items = [val_set[j] for j in range(i, min(i + batch, len(val_set)))]
        lq = torch.stack([e["lq"] for e in items]).cuda()
        gt = torch.stack([e["gt"] for e in items]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            z = encode(model, lq, teacher)
            zt = teacher_latents(z, lq, vae_fp)
            ref = decode(model, zt, teacher_pred(model, teacher, zt, prompt), vae_fp).float()
            x = decode(model, z, unet_pred(model, z, prompt)).float()
        n = len(items)
        sums["mse"] += F.mse_loss(x, gt).item() * n
        sums["lpips"] += net_lpips(x, gt).sum().item()
        sums["mse_fp"] += F.mse_loss(x, ref).item() * n
        sums["lpips_fp"] += net_lpips(x, ref).sum().item()
    clear_gate_records(model.unet)
    k = len(val_set)
    return {"psnr": psnr(sums["mse"] / k), "lpips": sums["lpips"] / k,
            "psnr_fp": psnr(sums["mse_fp"] / k), "lpips_fp": sums["lpips_fp"] / k}

# ---------------------------------------------------------------- state

def save_checkpoint(out, model, names, step, lora=False, source=None, vae=None, base="freqortho"):
    path = out / "checkpoints" / f"binary_{step}.pt"
    content = pack(model.unet, names, lora=lora)
    content["base"] = base   # read by test.py and binary/make_lowbit.py
    if source:
        content.update(pack_lowbit(model.unet, source))
    if vae:
        content["vae"] = vae
    torch.save(content, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)

def save_state(path, params, optimizer, scaler, step, dm=None, gan=None):
    state = {"step": step, "shadow": [p.detach().cpu() for p in params], "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(),
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state()}}
    if dm is not None:
        state["dm"] = dm.state_dict()
    if gan is not None:
        state["gan"] = gan.state_dict()
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)

def load_state(path, params, optimizer, scaler, dm=None, gan=None):
    state = torch.load(path, map_location="cpu", weights_only=False)   # our own file (it holds the RNG states)
    with torch.no_grad():
        for p, v in zip(params, state["shadow"], strict=True):
            p.copy_(v)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state(state["rng"]["cuda"])
    if dm is not None:
        dm.load_state_dict(state["dm"])
    if gan is not None:
        gan.load_state_dict(state["gan"])
    return state["step"]

def append_json(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

def check_config(out, args):
    """Write config.json on the first start; on a resume, refuse changed settings."""

    path = out / "config.json"
    cfg = {k: getattr(args, k) for k in FIXED_ARGS}
    if path.exists():
        old = json.loads(path.read_text())
        changed = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k, LATER_ARGS.get(k)) != v}
        if changed:
            raise SystemExit(f"Settings differ from the run in {out} (old, new): {changed}")
    else:
        path.write_text(json.dumps(cfg, indent=1) + "\n")

# ---------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)
    start_time = time.time()
    out = Path(args.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    if (out / "FINISHED").exists():
        print(f"{out}: already finished")
        return
    check_config(out, args)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)

    import lpips
    model = build_model(args.base, args.init_weights, args.sd_path)
    with torch.no_grad():
        prompt = model.encode_prompt([""]).float()
    model.text_encoder = None   # not needed any more: 1.3 GB
    torch.cuda.empty_cache()
    net_lpips = lpips.LPIPS(net="alex").cuda().eval()
    net_lpips.requires_grad_(False)
    sizes = group_sizes(model.unet)
    calib = args.mode == "calib"
    lowbit, source, ranges, vae, vae_fp = None, None, [], None, None
    if args.lowbit:
        lowbit = torch.load(args.lowbit, map_location="cpu", weights_only=True)
        source, vae = lowbit["source"], lowbit.get("vae")
        if vae and args.base == "adcsr":
            raise SystemExit(f"{args.lowbit}: a quantized VAE, and AdcSR has no VAE")
        if lowbit.get("base", "freqortho") != args.base:
            raise SystemExit(f"{args.lowbit} is a checkpoint of {lowbit.get('base', 'freqortho')}, not of --base {args.base}")
        params, names = binarize_layers(model.unet, lambda n: n in lowbit["layers"] or n in lowbit["weights"])
        ranges = attach(model.unet, lowbit)
        names = [n for n in names if n in lowbit["layers"]]
        print(f"{args.lowbit}: {len(lowbit['weights'])} layers with 8- or 4-bit weights, {len(lowbit['inputs'])} with "
              f"quantized inputs", flush=True)
        if vae:   # the teacher keeps a full-precision copy; copied before checkpoint_modules (it rebinds forward)
            vae_fp = copy.deepcopy(model.vae).requires_grad_(False)
            load_lowbit(model.vae, vae)
            print(f"VAE of the student: {len(vae['weights'])} layers at 8 bits", flush=True)
    else:
        keep_layers = load_plan(args.keep_layers, args.base) if args.keep_layers else []
        params, names = binarize_layers(model.unet, selector(keep_fp=args.keep_fp, keep_layers=keep_layers), fixed_signs=calib)
        unknown = set(keep_layers) - {n for n, _ in binarizable(model.unet)}
        if unknown:
            raise SystemExit(f"{args.keep_layers}: {len(unknown)} layers not in the UNet, e.g. {sorted(unknown)[:3]}")
    if args.lambda_lpips > 0:
        # the decoded image needs gradients for LPIPS: without recomputation the 512px decoder does not fit
        checkpoint_modules(model.decoder_blocks() if hasattr(model, "decoder_blocks") else decoder_blocks(model.vae))
    n_bin = sum(model.unet.get_submodule(n).weight.numel() for n in names)
    teacher = None
    if calib:   # the LoRAs of the student change: the teacher is a frozen full-precision copy
        teacher = build_model(args.base, args.init_weights, args.sd_path, mixed_precision="fp16")
        loras = list(lora_parameters(model.unet).values())
        for p in loras:
            p.requires_grad_(True)
        params = params + loras
    weights, params = params, params + ranges
    taps = None
    if args.lambda_feat > 0:
        tap = FeatureTap(model.unet)
        taps = (tap, FeatureTap(teacher.unet) if teacher else tap)
    dm = None
    if args.lambda_dm > 0:
        from segesr.dmloss import DistributionMatching
        dm_device = f"cuda:{torch.cuda.device_count() - 1}"
        dm = DistributionMatching.from_pretrained(args.sd_path, dm_device, rank=args.dm_rank, lr=args.dm_lr)
        print(f"Distribution matching: scores on {dm_device}, {sum(p.numel() for p in dm.params) / 1e6:.2f}M LoRA "
              f"parameters of the fake score", flush=True)
    gan = None
    if args.lambda_gan > 0:
        from segesr.ganloss import Adversarial
        gan = Adversarial(args.gan_backbone, lr=args.gan_lr, size=args.gan_size)
        print(f"Adversarial loss: DINOv2 from {args.gan_backbone}, {sum(p.numel() for p in gan.params) / 1e6:.2f}M "
              f"parameters in the discriminator heads", flush=True)
    print(f"Mode {args.mode}: {sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters", flush=True)
    unet_total = sum(p.numel() for p in model.unet.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.99), foreach=False)
    scaler = torch.amp.GradScaler("cuda")

    all_stems = stems(args.data_dir)
    lq_dir = "lr" if args.base == "adcsr" else "sr_bicubic"
    train_set = PairedSet(args.data_dir, all_stems[:-args.val_count], flip=True, lq_dir=lq_dir)
    val_set = PairedSet(args.data_dir, all_stems[-args.val_count:], lq_dir=lq_dir)
    print(f"{len(names)} binary layers, {n_bin / 1e6:.1f}M of {sizes['all'] / 1e6:.1f}M binarizable weights "
          f"({unet_total / 1e6:.1f}M UNet parameters with the LoRAs); kept in full precision: {args.keep_fp or 'none'}{f' + {len(keep_layers)} layers of {args.keep_layers}' if args.keep_layers else ''}; "
          f"{len(train_set)} training images, {len(val_set)} validation images", flush=True)

    state_path = out / "state.pt"
    if state_path.exists():
        step = load_state(state_path, params, optimizer, scaler, dm, gan)
        print(f"Resumed at step {step}", flush=True)
    else:
        step = 0
        if lowbit:
            n = load_shadows(model.unet, lowbit, Path(source["run"]) / "state.pt")
            print(f"Shadow weights of {n} 1-bit layers from {source['run']}, step {source['step']}", flush=True)
        append_json(out / "val.jsonl", {"step": 0, **validate(model, teacher, prompt, net_lpips, val_set, vae_fp=vae_fp)})
        save_checkpoint(out, model, names, 0, calib, source, vae, args.base)   # zero-shot binarization of the base model
    data = batches(train_set, args, step)

    sums, n_sums, t_log = {}, 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    def train_mode():
        if args.gradient_checkpointing:   # train mode only for the checkpointing (no dropout in the SD UNet)
            model.unet.train()
            model.unet.enable_gradient_checkpointing()

    train_mode()
    while step < args.max_steps:
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else args.lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = next(data)
            loss, parts = compute_losses(model, teacher, prompt, net_lpips, batch["lq"].cuda(), args, vae_fp, taps, dm,
                                         gan, batch["gt"].cuda() if gan and args.gan_real == "gt" else None)
            scaler.scale(loss / args.grad_accum).backward()
            if gan is not None:
                parts["gan_d"] = gan.update()
            if dm is not None:
                fake = dm.update_fake(prompt)
                if math.isfinite(fake):   # a skipped step (overflow) is counted in dm_skipped instead
                    parts["dm_fake"] = fake
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v / args.grad_accum
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(weights, 1.0).item()
        if ranges:   # apart: their gradients sum over whole feature maps and would dominate the norm
            torch.nn.utils.clip_grad_norm_(ranges, 1.0)
        scaler.step(optimizer)
        scaler.update()
        clear_gate_records(model.unet)
        step += 1
        n_sums += 1

        if step % args.log_every == 0:
            rec = {"step": step, **{k: v / n_sums for k, v in sums.items()}, "grad_norm": grad_norm,
                   "sec_per_step": (time.time() - t_log) / args.log_every,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            if dm is not None and dm.device != torch.device("cuda:0"):
                rec["dm_peak_mem_gb"] = torch.cuda.max_memory_allocated(dm.device) / 2 ** 30
            if dm is not None:
                rec["dm_skipped"] = dm.skipped
            append_json(out / "log.jsonl", rec)
            print(json.dumps(rec), flush=True)
            sums, n_sums, t_log = {}, 0, time.time()
        if step % args.val_every == 0 or step == args.max_steps:
            append_json(out / "val.jsonl", {"step": step, **validate(model, teacher, prompt, net_lpips, val_set, vae_fp=vae_fp)})
            train_mode()
        if step % args.save_every == 0 or step == args.max_steps:
            save_checkpoint(out, model, names, step, calib, source, vae, args.base)
            save_state(state_path, params, optimizer, scaler, step, dm, gan)
        if args.stop_after_minutes and time.time() - start_time > 60 * args.stop_after_minutes and step < args.max_steps:
            save_state(state_path, params, optimizer, scaler, step, dm, gan)
            print(f"Stopped for the time limit at step {step}; run the same command again to resume.", flush=True)
            return

    (out / "FINISHED").write_text(f"{step}\n")
    print(f"Finished at step {step}", flush=True)

if __name__ == "__main__":
    main()
