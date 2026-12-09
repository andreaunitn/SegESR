"""
SegESR on FreqOrtho-SR: training of the SAM 2 conditioning of a one-step model, from the official FreqOrtho-SR weights.

Modes:
  --mode branches   FreqOrtho-SR stays frozen (both LoRAs active, as at inference) and only the SAM 2 branches are
                    trained: SICA and the spatial SMCA after each transformer of the UNet, behind zero-initialized
                    convs (segesr/onestep/sam_branches.py), so the model starts exactly as FreqOrtho-SR.
                    --no_image / --no_mask leave out one of the two; --mask_min_channels keeps the SMCA on the
                    coarse blocks only, --no_mask_beta leaves out its beta.
  --mode lora       No branches: the semantic LoRA of FreqOrtho-SR is trained, as in its semantic phase. With the
                    SAM 2 loss this uses SAM 2 in training only, so it is not needed at inference.

Losses: those of the semantic phase of FreqOrtho-SR, L2 + 2 LPIPS + CSD (without OGP: the pixel LoRA does not change),
plus the SAM 2 perceptual loss of SegESR (Eq. 8: MSE between the SAM 2 encoder features of the output and of the GT),
with weight --lambda_sam (0 turns it off).

Data: the SegESR paired training set (gt/, sr_bicubic/, tag/, sam_embeds/, seg_embeds/ by stem), whose SAM 2 inputs are
computed on the bicubic LR; the last --val_count stems are held out for validation. As in FreqOrtho-SR, the prompt is
the RAM tags of the GT (null with probability --null_text_ratio) in training and empty at inference and validation.

Outputs in --output_dir: checkpoints/sam_branches_<step>.pt (branches) or checkpoints/model_<step>.pkl (lora, the
FreqOrtho-SR format), state.pt (resuming), log.jsonl (losses), val.jsonl (validation), config.json, FINISHED.
With --stop_after_minutes the run saves its state and stops in time for the job limit; running the same command again
resumes it.

Usage (from the repository root, one-step environment, one GPU; on the cluster: cluster/onestep_train.sh):
  python train.py --output_dir preset/train_output/freqortho_sam/full
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
FREQORTHO_DIR = ROOT / "preset" / "external" / "FreqOrtho-SR"

# Negative prompt of the CSD loss: the default of FreqOrtho-SR and PiSA-SR (src/my_utils/training_utils.py)
NEG_PROMPT = ("painting, oil painting, illustration, drawing, art, sketch, oil painting, cartoon, CG Style, 3D render, "
              "unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, signature, "
              "jpeg artifacts, deformed, lowres, over-smooth")

SEM_ADAPTERS = ["default_encoder_sem", "default_decoder_sem", "default_others_sem"]
ALL_ADAPTERS = ["default_encoder_pix", "default_decoder_pix", "default_others_pix"] + SEM_ADAPTERS

# Arguments that must not change when a run is resumed
FIXED_ARGS = ["mode", "no_image", "no_mask", "mask_min_channels", "no_mask_beta", "data_dir", "init_weights", "sd_path", "batch_size", "grad_accum", "lr", "zero_init_lr", "warmup_steps",
              "lambda_l2", "lambda_lpips", "lambda_csd", "lambda_sam", "cfg_csd", "min_dm_step_ratio",
              "max_dm_step_ratio", "null_text_ratio", "val_count", "seed", "sam_model_size"]

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--mode", choices=["branches", "lora", "guide"], default="branches",
                   help="branches: the SAM 2 branches; lora: the semantic LoRA; guide: the LR guidance branch "
                        "(segesr/onestep/guide_branch.py, needs --no-gradient_checkpointing).")
    p.add_argument("--no_image", action="store_true", help="Branches without SICA.")
    p.add_argument("--no_mask", action="store_true", help="Branches without the spatial SMCA.")
    p.add_argument("--mask_min_channels", type=int, default=0,
                   help="The SMCA only on the transformers with at least this many channels (1280: the 6 coarse blocks "
                        "of SD 2.1, at 1/4 and 1/8 of the latent resolution); 0 puts it on all of them.")
    p.add_argument("--no_mask_beta", action="store_true", help="SMCA without beta: the masks only rescale the features.")
    p.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    p.add_argument("--init_weights", default="preset/models/freqortho/freqortho_sr.pkl")
    p.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    p.add_argument("--sam_model_size", default="large")
    p.add_argument("--max_steps", type=int, default=4000, help="Optimizer steps.")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--zero_init_lr", type=float, default=1e-5,
                   help="Learning rate of the convs that start at zero (the ZeroConv after SICA, gamma and beta of the SMCA): "
                        "each sums hundreds of channels, so they change the output fast.")
    p.add_argument("--warmup_steps", type=int, default=0,
                   help="Steps over which every learning rate grows linearly from 0 to its value.")
    p.add_argument("--lambda_l2", type=float, default=1.0)
    p.add_argument("--lambda_lpips", type=float, default=2.0)
    p.add_argument("--lambda_csd", type=float, default=1.0)
    p.add_argument("--lambda_sam", type=float, default=0.1)
    p.add_argument("--cfg_csd", type=float, default=7.5)
    p.add_argument("--min_dm_step_ratio", type=float, default=0.02)
    p.add_argument("--max_dm_step_ratio", type=float, default=0.5)
    p.add_argument("--null_text_ratio", type=float, default=0.5)
    p.add_argument("--val_count", type=int, default=64, help="Last stems of the data, held out for validation.")
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--stop_after_minutes", type=float, default=None,
                   help="Save the state and stop after this time (resume by running the same command again).")
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True,
                   help="Recompute the UNet activations in the backward pass (memory headroom on 24 GB GPUs).")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)
    if args.mode != "branches" and (args.no_image or args.no_mask):
        p.error("--no_image and --no_mask are options of --mode branches.")
    if args.no_mask and (args.mask_min_channels or args.no_mask_beta):
        p.error("--mask_min_channels and --no_mask_beta change the SMCA, which --no_mask leaves out.")
    if args.mode != "branches" and (args.mask_min_channels or args.no_mask_beta):
        p.error("--mask_min_channels and --no_mask_beta are options of --mode branches.")
    if args.no_image and args.no_mask:
        p.error("--no_image and --no_mask together leave no branch: use --mode lora.")
    if args.mode == "guide" and args.gradient_checkpointing:
        p.error("--mode guide needs --no-gradient_checkpointing: its features are computed outside the UNet blocks.")
    return args

# ---------------------------------------------------------------- data

def stems(data_dir):
    """Stems with every file the training needs, sorted."""

    root = Path(data_dir)
    found = sorted(p.stem for p in (root / "gt").glob("*.png"))
    needed = [("sr_bicubic", ".png"), ("tag", ".txt"), ("sam_embeds", ".pt"), ("seg_embeds", ".pt")]
    missing = [s for s in found if not all((root / d / f"{s}{ext}").exists() for d, ext in needed)]
    if missing:
        raise SystemExit(f"{len(missing)} stems of {root}/gt lack a file of {needed}, e.g. {missing[:3]}")
    return found

class PairedSet(Dataset):
    """GT and bicubic LR (512 x 512, in [-1, 1]), the GT tags and the SAM 2 inputs of the bicubic LR."""

    def __init__(self, data_dir, names, flip=False):
        self.root, self.names, self.flip = Path(data_dir), names, flip

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        gt = TF.to_tensor(Image.open(self.root / "gt" / f"{name}.png").convert("RGB")) * 2 - 1
        lq = TF.to_tensor(Image.open(self.root / "sr_bicubic" / f"{name}.png").convert("RGB")) * 2 - 1
        img = torch.load(self.root / "sam_embeds" / f"{name}.pt", map_location="cpu", weights_only=True).float()
        seg = torch.load(self.root / "seg_embeds" / f"{name}.pt", map_location="cpu", weights_only=True).float()
        img = img.reshape(img.shape[-3:])                  # (1152, 32, 32)
        seg = seg.reshape(-1, *seg.shape[-2:])             # (N, 256, 256)
        tag = (self.root / "tag" / f"{name}.txt").read_text().strip()
        if self.flip and random.random() < 0.5:
            gt, lq, img, seg = (x.flip(-1) for x in (gt, lq, img, seg))
        return {"gt": gt, "lq": lq, "sam_img": img, "sam_seg": seg, "tag": tag}

def collate(examples):
    """Stacks a batch; the variable number of masks is padded with all-zero maps (left out of the mask map)."""

    batch = {key: torch.stack([e[key] for e in examples]) for key in ("gt", "lq", "sam_img")}
    masks = max(e["sam_seg"].shape[0] for e in examples)
    seg = examples[0]["sam_seg"].new_zeros(len(examples), masks, *examples[0]["sam_seg"].shape[-2:])
    for i, e in enumerate(examples):
        seg[i, :e["sam_seg"].shape[0]] = e["sam_seg"]
    batch["sam_seg"] = seg
    batch["tag"] = [e["tag"] for e in examples]
    return batch

def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)

def batches(dataset, args, start_step):
    """Endless batches; the order depends on the seed and on the step the run (re)starts from."""

    epoch = 0
    while True:
        gen = torch.Generator().manual_seed(args.seed + 1_000_003 * start_step + epoch)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen,
                            num_workers=args.num_workers, worker_init_fn=seed_worker, collate_fn=collate)
        yield from loader
        epoch += 1

# ---------------------------------------------------------------- models

def freqortho_namespace(official, args):
    """The settings PiSASR (pisasr.py of FreqOrtho-SR) is built with, taken from the official checkpoint."""

    experts = official.get("num_experts_pix", 1)
    return SimpleNamespace(
        pretrained_model_path=args.sd_path, pretrained_model_path_csd=args.sd_path, resume_ckpt=None,
        lora_rank_unet_pix=official["lora_rank_unet_pix"], lora_rank_unet_sem=official["lora_rank_unet_sem"],
        num_experts_pix=experts, top_k_pix=official.get("top_k_pix", experts),
        num_shared_experts_pix=official.get("num_shared_experts_pix", 0),
        use_freq_gate=official.get("use_freq_gate", False), freq_dim=official.get("freq_dim", 7),
        num_freq_bands=official.get("num_freq_bands", 4), timesteps1=1,
        enable_xformers_memory_efficient_attention=False, null_text_ratio=args.null_text_ratio,
    )

def build_models(args, device):
    sys.path.insert(0, str(FREQORTHO_DIR))   # pisasr.py puts its vendored peft first on the path itself
    from pisasr import CSDLoss, PiSASR
    import lpips
    from segesr.onestep.guide_branch import GuideBranch
    from segesr.onestep.sam_branches import SamBranches
    from segesr.onestep.sam2_inputs import load_encoder

    official = torch.load(args.init_weights, map_location="cpu", weights_only=False)
    ns = freqortho_namespace(official, args)
    model = PiSASR(ns)

    # Official LoRA weights (pixel experts with their gates, and semantic); the modules must be the official ones
    lora = {n: p for n, p in model.unet.named_parameters() if "lora" in n}
    if set(lora) != set(official["state_dict_unet"]):
        diff = set(lora) ^ set(official["state_dict_unet"])
        raise SystemExit(f"LoRA parameters differ from {args.init_weights}: {sorted(diff)[:5]}")
    with torch.no_grad():
        for n, p in lora.items():
            p.copy_(official["state_dict_unet"][n])

    model.unet.set_adapter(ALL_ADAPTERS)
    model.unet.requires_grad_(False)
    model.unet.train()   # no dropout in FreqOrtho-SR; train mode only enables gradient checkpointing
    if args.gradient_checkpointing:
        model.unet.enable_gradient_checkpointing()

    branches = None
    if args.mode == "branches":
        branches = SamBranches(model.unet, use_image=not args.no_image, use_mask=not args.no_mask,
                               mask_min_channels=args.mask_min_channels, mask_beta=not args.no_mask_beta).to(device)
        branches.attach(model.unet)
        trainable = list(branches.parameters())
    elif args.mode == "guide":
        branches = GuideBranch(model.unet).to(device)
        branches.attach(model.unet)
        trainable = list(branches.parameters())
    else:
        for n, p in model.unet.named_parameters():
            if "lora" in n and "sem" in n:
                p.requires_grad_(True)
        trainable = [p for n, p in model.unet.named_parameters() if "lora" in n and "sem" in n]
    assert trainable and all(p.requires_grad for p in trainable)

    csd = CSDLoss(args=ns, accelerator=SimpleNamespace(mixed_precision="fp16", device=device))
    csd.requires_grad_(False)
    net_lpips = lpips.LPIPS(net="vgg").to(device)
    net_lpips.requires_grad_(False)
    sam_encoder = load_encoder(args.sam_model_size, device) if args.lambda_sam > 0 else None
    return model, ns, branches, trainable, csd, net_lpips, sam_encoder

def forward(model, ns, branches, batch, prompts, device):
    """The one-step output (image in [-1, 1], latent) and the prompt embeddings, with the SAM 2 inputs if needed."""

    lq, gt = batch["lq"].to(device), batch["gt"].to(device)
    text = {"prompt": prompts, "neg_prompt": [NEG_PROMPT] * len(prompts), "null_prompt": [""] * len(prompts)}
    if branches is None:
        out = model(lq, gt, batch=text, args=ns)
    elif getattr(branches, "kind", None) == "guide":
        with branches.condition(branches.encode(lq)):
            out = model(lq, gt, batch=text, args=ns)
    else:
        with branches.condition(batch["sam_img"].to(device), batch["sam_seg"].to(device)):
            out = model(lq, gt, batch=text, args=ns)
    model.reset_mole_gate_stats()   # the MoE gates record their outputs in train mode (for a loss we do not use)
    return out

def sam_features(encoder, image):
    """SAM 2 encoder features of an image in [-1, 1] (SamPerceptualLoss of SegESR: ImageNet normalization)."""

    mean = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(1, 3, 1, 1)
    x = ((image.float() * 0.5 + 0.5) - mean) / std
    return encoder(x.half())["vision_features"].float()

def compute_losses(model, ns, branches, csd, net_lpips, sam_encoder, batch, args, device):
    # As train_pisasr.py: the GT tags, ", " and the (empty) positive prompt. PiSASR.forward gives the UNet the null
    # prompt instead with probability null_text_ratio; CSD always uses the tags
    prompts = [f"{tag}, " for tag in batch["tag"]]
    gt = batch["gt"].to(device)
    with torch.autocast("cuda", dtype=torch.float16):
        x, z, prompt_embeds, neg_embeds = forward(model, ns, branches, batch, prompts, device)
        xf, gtf = x.float(), gt.float()
        l2 = F.mse_loss(xf, gtf)
        lcsd = csd.cal_csd(z, prompt_embeds, neg_embeds, SimpleNamespace(
            min_dm_step_ratio=args.min_dm_step_ratio, max_dm_step_ratio=args.max_dm_step_ratio, cfg_csd=args.cfg_csd))
    with torch.autocast("cuda", enabled=False):   # in fp16 the gradient of LPIPS overflows
        lp = net_lpips(xf, gtf).mean()
    total = args.lambda_l2 * l2 + args.lambda_lpips * lp + args.lambda_csd * lcsd
    parts = {"l2": l2.item(), "lpips": lp.item(), "csd": lcsd.item()}
    if sam_encoder is not None:
        with torch.no_grad():
            target = sam_features(sam_encoder, gtf)
        lsam = F.mse_loss(sam_features(sam_encoder, xf), target)
        total = total + args.lambda_sam * lsam
        parts["sam"] = lsam.item()
    return total, parts

def psnr(mse):
    return 10 * math.log10(4.0 / max(mse, 1e-12))   # images in [-1, 1]: peak-to-peak 2

@torch.no_grad()
def validate(model, ns, branches, net_lpips, val_set, device):
    """PSNR and LPIPS on the held-out stems, with the empty prompt of inference and fixed random numbers; with
    branches, also branch_change: the mean over images and blocks of ||change|| / ||features|| made by the branches."""

    ns = SimpleNamespace(**{**vars(ns), "null_text_ratio": 0.0})
    py_state = random.getstate()
    if branches is not None:
        branches.changes = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(0)
        mse = lp = 0.0
        for i in range(len(val_set)):
            batch = collate([val_set[i]])
            with torch.autocast("cuda", dtype=torch.float16):
                x, _, _, _ = forward(model, ns, branches, batch, [""], device)
            gt = batch["gt"].to(device).float()
            mse += F.mse_loss(x.float(), gt).item()
            lp += net_lpips(x.float(), gt).mean().item()
    random.setstate(py_state)
    n = len(val_set)
    result = {"psnr": psnr(mse / n), "lpips": lp / n}
    if branches is not None:
        result["branch_change"] = sum(branches.changes) / max(len(branches.changes), 1)
        branches.changes = None
    return result

# ---------------------------------------------------------------- state

def trainable_state(model, branches):
    if branches is not None:
        return {k: v.detach().cpu() for k, v in branches.state_dict().items()}
    return {n: p.detach().cpu() for n, p in model.unet.named_parameters() if "lora" in n and "sem" in n}

def load_trainable_state(model, branches, state):
    if branches is not None:
        branches.load_state_dict(state)
        return
    params = dict(model.unet.named_parameters())
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v)

def parameter_groups(branches, trainable, args):
    """The optimizer groups: the convs that start at zero get --zero_init_lr, everything else --lr."""

    if branches is None:
        return [{"params": trainable, "lr": args.lr}]
    zero_init = [p for name, p in branches.named_parameters() if is_zero_init(name)]
    others = [p for name, p in branches.named_parameters() if not is_zero_init(name)]
    return [group for group in ({"params": others, "lr": args.lr}, {"params": zero_init, "lr": args.zero_init_lr})
            if group["params"]]

def is_zero_init(name):
    """Parameters of the branches that start at zero: the ZeroConv after SICA, the gamma and beta convs of the SMCA,
    the output projections of the LR guidance branch."""

    return name.startswith(("image_out.", "guide_out.")) or ".to_gamma." in name or ".to_beta." in name

def save_checkpoint(out, model, branches, step):
    if branches is not None:
        from segesr.onestep.sam_branches import save_branches
        save_branches(branches, out / "checkpoints" / f"sam_branches_{step}.pt")
    else:
        model.save_model(str(out / "checkpoints" / f"model_{step}.pkl"))

def save_state(path, model, branches, optimizer, scaler, step):
    state = {"step": step, "trainable": trainable_state(model, branches), "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(),
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state()}}
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)

def load_state(path, model, branches, optimizer, scaler):
    state = torch.load(path, map_location="cpu", weights_only=False)   # our own file (it holds the RNG states)
    load_trainable_state(model, branches, state["trainable"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state(state["rng"]["cuda"])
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
        defaults = vars(parse_args(["--output_dir", str(out)]))   # settings added after the run started
        changed = {k: (old.get(k, defaults[k]), v) for k, v in cfg.items() if old.get(k, defaults[k]) != v}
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
    device = torch.device("cuda")

    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    model, ns, branches, trainable, csd, net_lpips, sam_encoder = build_models(args, device)
    optimizer = torch.optim.AdamW(parameter_groups(branches, trainable, args), betas=(0.9, 0.999), weight_decay=1e-2,
                                  eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")

    names = stems(args.data_dir)
    train_names, val_names = names[:-args.val_count], names[-args.val_count:]
    dataset = PairedSet(args.data_dir, train_names, flip=True)
    val_set = PairedSet(args.data_dir, val_names)
    print(f"Mode {args.mode} (image: {not args.no_image}, mask: {not args.no_mask}, mask min channels: "
          f"{args.mask_min_channels}, mask beta: {not args.no_mask_beta}, lambda_sam: {args.lambda_sam}); {len(train_names)} training "
          f"images, {len(val_names)} validation images; {sum(p.numel() for p in trainable):,} trainable parameters",
          flush=True)

    state_path = out / "state.pt"
    if state_path.exists():
        step = load_state(state_path, model, branches, optimizer, scaler)
        print(f"Resumed at step {step}", flush=True)
    else:
        step = 0
        append_json(out / "val.jsonl", {"step": 0, **validate(model, ns, branches, net_lpips, val_set, device)})
        save_checkpoint(out, model, branches, 0)   # the starting point: the base model (branches at zero)
    data = batches(dataset, args, step)

    sums, n_sums, t_log = {}, 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    while step < args.max_steps:
        for _ in range(args.grad_accum):
            loss, parts = compute_losses(model, ns, branches, csd, net_lpips, sam_encoder, next(data), args, device)
            scaler.scale(loss / args.grad_accum).backward()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n_sums += 1
        warmup = min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else 1.0
        for group in optimizer.param_groups:
            group["lr"] = group.setdefault("base_lr", group["lr"]) * warmup   # base_lr is kept in the optimizer state
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0:
            rec = {"step": step, **{k: v / n_sums for k, v in sums.items()}, "grad_norm": grad_norm,
                   "sec_per_step": (time.time() - t_log) / args.log_every,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            if getattr(branches, "kind", None) == "guide":   # how far the zero-initialized convs have moved
                rec["guide_out_abs"] = sum(c.weight.abs().mean().item() for c in branches.guide_out) / len(branches.guide_out)
            elif branches is not None:
                rec["image_out_abs"] = (sum(c.weight.abs().mean().item() for c in branches.image_out) / len(branches.image_out)) if branches.use_image else None
                modulations = [branches.mask_modulations[i] for i in branches.mask_blocks]   # blocks with the SMCA
                rec["mask_gamma_abs"] = (sum(m.to_gamma.weight.abs().mean().item() for m in modulations) / len(modulations)) if modulations else None
            append_json(out / "log.jsonl", rec)
            print(json.dumps(rec), flush=True)
            sums, n_sums, t_log = {}, 0, time.time()
        if step % args.val_every == 0 or step == args.max_steps:
            append_json(out / "val.jsonl", {"step": step, **validate(model, ns, branches, net_lpips, val_set, device)})
        if step % args.save_every == 0 or step == args.max_steps:
            save_checkpoint(out, model, branches, step)
            save_state(state_path, model, branches, optimizer, scaler, step)
        if args.stop_after_minutes and time.time() - start_time > 60 * args.stop_after_minutes and step < args.max_steps:
            save_state(state_path, model, branches, optimizer, scaler, step)
            print(f"Stopped for the time limit at step {step}; run the same command again to resume.", flush=True)
            return

    (out / "FINISHED").write_text(f"{step}\n")
    print(f"Finished at step {step}", flush=True)

if __name__ == "__main__":
    main()
