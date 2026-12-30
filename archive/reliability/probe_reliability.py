"""
Test v1 of the reliability maps (roadmap: rel-v1): do the internal features of the FreqOrtho UNet tell more about
invented detail than its output? Three probes (segesr/reliability/probe.py) are trained together, on the same batches
of LSDIR (the training images of the v0 head; the last --val images are held out, as in train_reliability.py):
    control     features of the frozen v0 head (from SR output and bicubic LR) only;
    unet        v0 features + the four UNet decoder block outputs (data_tools/unet_features.py);
    unet_only   the UNet features only.
Every source is standardized per channel with the mean and std of the first --norm_images training images (0: off).
Same targets and loss as v0. Each epoch every probe is validated (AUROC); its best state is evaluated at the end on
RealSR and DRealSR, with the v0 head itself as reference -> <out>/eval_best/results.json.
Verdict: KILL if the unet probe gains less than --min_gain AUROC over the control on DRealSR.

Usage (from the repository root, SegESR environment; on the cluster: cluster/reliability_probe.sh, which first
extracts the UNet features):
  python probe_reliability.py --run v1probe
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data_tools.reliability_targets import luminance, window_stats
from segesr.reliability.data import load_pair
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY, ReliabilityHead, auroc, head_loss, spearman
from segesr.reliability.probe import (UNET_KEYS, Probe, ProbeData, channel_stats, collate_eval, load_unet_features,
                                      v0_features)
from test_reliability import metrics

ROOT = Path(__file__).resolve().parent
UNET_CHANNELS = {"up0": 1280, "up1": 1280, "up2": 640, "up3": 320}
V0_CHANNELS = 192
PROBES = {"control": ("v0",), "unet": ("v0",) + UNET_KEYS, "unet_only": UNET_KEYS}

class TestData(Dataset):
    """A test set: FreqOrtho outputs, bicubic LR, targets from the HR (as test_reliability.py) and UNet features."""

    def __init__(self, dataset, feature_dir, sr_root="preset/datasets/output/freqortho", sample="sample00"):
        self.sr_dir = ROOT / sr_root / dataset / sample
        self.test_dir = ROOT / "preset/datasets/test_datasets" / dataset
        self.feature_dir = Path(feature_dir)
        self.names = sorted(p.name for p in self.sr_dir.glob("*.png"))
        if not self.names:
            raise SystemExit(f"No outputs in {self.sr_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        sr, bic = load_pair(self.sr_dir / name, self.test_dir / "test_LR" / name)
        rho, e_sr, _ = window_stats(luminance(self.sr_dir / name), luminance(self.test_dir / "test_HR" / name))
        item = {"sr": sr, "bic": bic, "rho": torch.from_numpy(rho), "valid": torch.from_numpy(e_sr > MIN_ENERGY),
                "name": name}
        item.update(load_unet_features(self.feature_dir / f"{Path(name).stem}.pt"))
        return item

def sources(batch, head, device):
    feats = {k: batch[k].to(device, non_blocking=True) for k in UNET_KEYS}
    sr, bic = batch["sr"].to(device, non_blocking=True), batch["bic"].to(device, non_blocking=True)
    with torch.no_grad():
        feats["v0"] = v0_features(head, sr, bic)
        ref = head(sr, bic)
    return feats, ref

@torch.no_grad()
def predict(probes, head, loader, device):
    """{probe name (and "v0"): (p of invented, predicted rho)} over the valid windows, and rho there."""

    for m in probes.values():
        m.eval()
    out, rho = {k: ([], []) for k in list(probes) + ["v0"]}, []
    for b in loader:
        feats, ref = sources(b, head, device)
        if ref.shape[-2:] != b["rho"].shape[-2:]:
            raise ValueError(f"{b['name']}: prediction {tuple(ref.shape[-2:])}, targets {tuple(b['rho'].shape[-2:])}")
        v = b["valid"]
        preds = {"v0": ref, **{k: m({s: feats[s] for s in PROBES[k]}) for k, m in probes.items()}}
        for k, pred in preds.items():
            pred = pred.float().cpu()
            out[k][0].append(torch.sigmoid(pred[:, 0])[v]); out[k][1].append(pred[:, 1][v])
        rho.append(b["rho"][v])
    for m in probes.values():
        m.train()
    return {k: (torch.cat(p).numpy(), torch.cat(r).numpy()) for k, (p, r) in out.items()}, torch.cat(rho).numpy()

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--run", default="v1probe")
    parser.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    parser.add_argument("--feature_root", default="preset/datasets/unet_features")
    parser.add_argument("--v0", default="preset/train_output/reliability_head/v0/best.pt")
    parser.add_argument("--out_root", default="preset/train_output/reliability_probe")
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--rho_weight", type=float, default=1.0)
    parser.add_argument("--proj", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--min_gain", type=float, default=0.01)
    parser.add_argument("--norm_images", type=int, default=0,
                        help="Training images for the per-channel standardization of the sources (0: none).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_datasets", nargs="*", default=["RealSR", "DRealSR"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_root) / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    ck = torch.load(args.v0, map_location="cpu")
    head = ReliabilityHead(**ck["config"]).to(device).eval().requires_grad_(False)
    head.load_state_dict(ck["model"])

    feature_dir = Path(args.feature_root) / "LSDIR"
    names = ProbeData.stems(args.data_dir, feature_dir)
    if len(names) <= args.val:
        raise SystemExit(f"Only {len(names)} images with features in {feature_dir}")
    train_loader = DataLoader(ProbeData(args.data_dir, names[:-args.val], feature_dir), args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(ProbeData(args.data_dir, names[-args.val:], feature_dir), args.batch_size,
                            num_workers=args.workers)
    print(f"Training images: {len(names) - args.val}, validation images: {args.val}", flush=True)

    channels = {"v0": V0_CHANNELS, **UNET_CHANNELS}
    probes = {k: Probe({s: channels[s] for s in srcs}, args.proj, args.width).to(device) for k, srcs in PROBES.items()}
    if args.norm_images:
        norm_loader = DataLoader(ProbeData(args.data_dir, names[:args.norm_images], feature_dir), args.batch_size,
                                 num_workers=args.workers)
        stats = channel_stats(sources(b, head, device)[0] for b in norm_loader)
        for m in probes.values():
            m.set_norm(stats)
        print(f"Per-channel standardization from {args.norm_images} images: std range "
              + ", ".join(f"{k} {s.min().item():.2f}-{s.max().item():.2f}" for k, (_, s) in sorted(stats.items())), flush=True)
    for k, m in probes.items():
        print(f"Probe {k}: {', '.join(PROBES[k])}; {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters",
              flush=True)
    params = [p for m in probes.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)   # disjoint parameters: as 3 optimizers
    total = args.epochs * len(train_loader)
    warmup = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup))))

    step, history = 0, []
    best = {k: (-1.0, None) for k in probes}
    for epoch in range(1, args.epochs + 1):
        t0, run = time.time(), []
        for b in train_loader:
            feats, _ = sources(b, head, device)
            rho, valid = b["rho"].to(device), b["valid"].to(device)
            losses, parts = {}, {}
            for k, m in probes.items():
                losses[k], parts[k] = head_loss(m({s: feats[s] for s in PROBES[k]}), rho, valid, args.rho_weight)
            opt.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            opt.step(); sched.step(); step += 1
            run.append([losses["unet"].item(), parts["unet"]["bce"], parts["unet"]["rho"],
                        losses["control"].item(), losses["unet_only"].item()])
            if step % 100 == 0:
                l, bce, r, lc, lu = np.mean(run[-100:], 0)
                print(f"epoch {epoch} step {step}/{total}: loss {l:.4f} (bce {bce:.4f}, rho {r:.4f}); "
                      f"control {lc:.4f}, unet_only {lu:.4f}, lr {sched.get_last_lr()[0]:.2e}", flush=True)

        preds, rho = predict(probes, head, val_loader, device)
        label = rho < INVENTED_RHO
        val = {"epoch": epoch, "step": step, "minutes": (time.time() - t0) / 60}
        for k, (p, _) in preds.items():
            val[f"{k}_auroc"] = auroc(p, label)
        val["auroc"], val["spearman_p"] = val["unet_auroc"], spearman(-preds["unet"][0], rho)   # shown by the dashboard
        history.append(val)
        print(f"epoch {epoch} validation AUROC: " + ", ".join(f"{k} {val[f'{k}_auroc']:.4f}" for k in preds)
              + f", {val['minutes']:.1f} min", flush=True)
        for k, m in probes.items():
            if val[f"{k}_auroc"] > best[k][0]:
                best[k] = (val[f"{k}_auroc"], copy.deepcopy(m.state_dict()))
        (out / "history.json").write_text(json.dumps(history, indent=2))

    for k, m in probes.items():
        m.load_state_dict(best[k][1])
    torch.save({k: m.state_dict() for k, m in probes.items()}, out / "best.pt")

    results = {}
    for ds in args.eval_datasets:
        loader = DataLoader(TestData(ds, Path(args.feature_root) / ds), 1, num_workers=args.workers,
                            collate_fn=collate_eval)
        preds, rho = predict(probes, head, loader, device)
        results[ds] = {k: metrics(p, rho_pred, rho, {}) for k, (p, rho_pred) in preds.items()}
        print(f"{ds}: " + ", ".join(f"{k} AUROC {r['auroc']:.3f} (Spearman {r['spearman_p']:+.3f})"
                                    for k, r in results[ds].items()), flush=True)
    verdict = None
    if "DRealSR" in results:
        gain = results["DRealSR"]["unet"]["auroc"] - results["DRealSR"]["control"]["auroc"]
        verdict = {"drealsr_gain": gain, "min_gain": args.min_gain, "kill": bool(gain < args.min_gain)}
        print(f"DRealSR AUROC gain of the UNet features over the control: {gain:+.4f} -> "
              f"{'KILL' if verdict['kill'] else 'PASS'}", flush=True)
    eval_dir = out / "eval_best"
    eval_dir.mkdir(exist_ok=True)
    (eval_dir / "results.json").write_text(json.dumps(
        {"best_val": {k: v for k, (v, _) in best.items()}, "results": results, "verdict": verdict}, indent=2))
    print(f"Results in {eval_dir / 'results.json'}")

if __name__ == "__main__":
    main()
