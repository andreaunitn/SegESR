"""
Training of the reliability head v0 (docs/reliability_maps_plan.md, section 3): a small CNN on (FreqOrtho output,
bicubic LR) that predicts, per 16x16 window, whether the detail above the LR Nyquist frequency is invented
(rho < 0.2) and its rho. FreqOrtho is not used here: its outputs on LSDIR are precomputed (cluster/reliability_data.sh).

Data: <data_dir>/{sr_freqortho, lr, reliability}; the last --val images (sorted stems) are held out for validation.
Each epoch the head is validated on them (AUROC, Spearman); the best is saved as best.pt, the last as last.pt (with the
optimizer: an interrupted run resumes from it). At the end best.pt is evaluated on the test sets (test_reliability.py)
-> <out>/eval_best/results.json.

Usage (from the repository root; on the cluster: cluster/reliability_head.sh):
  python train_reliability.py --run v0
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from segesr.reliability.data import ReliabilityData
from segesr.reliability.head import INVENTED_RHO, ReliabilityHead, auroc, head_loss, spearman
from test_reliability import evaluate

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    p, rho_pred, rho = [], [], []
    for b in loader:
        pred = model(b["sr"].to(device), b["bic"].to(device)).float().cpu()
        v = b["valid"]
        p.append(torch.sigmoid(pred[:, 0])[v]); rho_pred.append(pred[:, 1][v]); rho.append(b["rho"][v])
    model.train()
    p, rho_pred, rho = (torch.cat(x).numpy() for x in (p, rho_pred, rho))
    return {"auroc": auroc(p, rho < INVENTED_RHO), "spearman_p": spearman(-p, rho),
            "spearman_rho": spearman(rho_pred, rho)}

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--run", default="v0")
    parser.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    parser.add_argument("--sr_dir", default="sr_freqortho", help="Folder of the SR outputs inside --data_dir.")
    parser.add_argument("--out_root", default="preset/train_output/reliability_head")
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--rho_weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_datasets", nargs="*", default=["RealSR", "DRealSR", "DIV2K"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_root) / args.run
    out.mkdir(parents=True, exist_ok=True)

    names = ReliabilityData.stems(args.data_dir, args.sr_dir)
    if len(names) <= args.val:
        raise SystemExit(f"Only {len(names)} images in {args.data_dir}")
    train_set = ReliabilityData(args.data_dir, names[:-args.val], args.sr_dir, augment=True)
    val_set = ReliabilityData(args.data_dir, names[-args.val:], args.sr_dir)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                              pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, args.batch_size, num_workers=args.workers)
    print(f"Training images: {len(train_set)}, validation images: {len(val_set)}", flush=True)

    config = {}
    model = ReliabilityHead(**config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(train_loader)
    warmup = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup))))

    epoch, step, best, history = 0, 0, -1.0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        epoch, step, best, history = ck["epoch"], ck["step"], ck["best"], ck["history"]
        print(f"Resumed from epoch {epoch}, step {step}", flush=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    model.train()
    while epoch < args.epochs:
        t0, run = time.time(), []
        for b in train_loader:
            pred = model(b["sr"].to(device, non_blocking=True), b["bic"].to(device, non_blocking=True))
            loss, parts = head_loss(pred, b["rho"].to(device), b["valid"].to(device), args.rho_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            run.append([loss.item(), parts["bce"], parts["rho"]])
            if step % 100 == 0:
                l, bce, rho = np.mean(run[-100:], 0)
                print(f"epoch {epoch + 1} step {step}/{total}: loss {l:.4f} (bce {bce:.4f}, rho {rho:.4f}), "
                      f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
        epoch += 1
        val = validate(model, val_loader, device)
        val.update(epoch=epoch, step=step, train_loss=float(np.mean([r[0] for r in run])),
                   minutes=(time.time() - t0) / 60)
        history.append(val)
        print(f"epoch {epoch} validation: AUROC {val['auroc']:.4f}, Spearman {val['spearman_p']:+.4f} "
              f"(rho head {val['spearman_rho']:+.4f}), {val['minutes']:.1f} min", flush=True)
        if val["auroc"] > best:
            best = val["auroc"]
            torch.save({"model": model.state_dict(), "config": config, "step": step, "val": val}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "config": config, "epoch": epoch, "step": step, "best": best, "history": history},
                   out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    if args.eval_datasets:
        ck = torch.load(out / "best.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        eval_dir = out / "eval_best"
        eval_dir.mkdir(exist_ok=True)
        results = evaluate(model, args.eval_datasets, device, eval_dir)
        (eval_dir / "results.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"],
                                                           "val": ck["val"], "results": results}, indent=2))
        print(f"Results in {eval_dir / 'results.json'}")

if __name__ == "__main__":
    main()
