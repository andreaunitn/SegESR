"""
Evaluation of the reliability head on test sets never seen in training (docs/reliability_maps_plan.md, section 4).

For each dataset: the SR outputs of FreqOrtho (preset/datasets/output/freqortho/<dataset>/sample00), the LR and HR
images (preset/datasets/test_datasets/<dataset>/test_{LR,HR}). The targets are computed here from the HR with
data_tools/reliability_targets.py, with the same window, band and thresholds as the training targets. Reported over
the valid windows (non-negligible high-passed SR energy):
    auroc               P(invented) of the head against the label rho < 0.2;
    spearman_p          rank correlation of -P(invented) with rho;
    spearman_rho        rank correlation of the predicted rho with rho;
    ece                 expected calibration error of P(invented), 10 bins;
    baselines           AUROC of GT-free single features with the better of the two signs (optimistic):
                        log SR high-band energy and the standard deviation of the bicubic LR in the window.
Results go to <out>/results.json, the maps to <out>/<dataset>.npz (names, pred (N, 2, h, w), rho, e_sr, e_gt).

Usage (from the repository root):
  python test_reliability.py --checkpoint preset/train_output/reliability_head/v0/best.pt \
      --datasets RealSR DRealSR DIV2K
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_tools.reliability_targets import luminance, window_stats, windows
from segesr.reliability.data import load_pair
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY, ReliabilityHead, auroc, spearman

ROOT = Path(__file__).resolve().parent

def ece(p, label, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - label[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))

def metrics(p, rho_pred, rho, baselines):
    """Window metrics; every argument is a 1-D array over the valid windows (baselines: dict name -> scores)."""

    label = rho < INVENTED_RHO
    out = {"windows": int(len(rho)), "invented_frac": float(label.mean()), "auroc": auroc(p, label),
           "spearman_p": spearman(-p, rho), "spearman_rho": spearman(rho_pred, rho), "ece": ece(p, label)}
    out["baselines"] = {k: max(a, 1 - a) for k, a in ((k, auroc(v, label)) for k, v in baselines.items())}
    return out

@torch.no_grad()
def evaluate_dataset(model, dataset, device, sr_root="preset/datasets/output/freqortho", sample="sample00"):
    """(metrics, maps) of one test set."""

    sr_dir = ROOT / sr_root / dataset / sample
    test_dir = ROOT / "preset/datasets/test_datasets" / dataset
    names = sorted(p.name for p in sr_dir.glob("*.png"))
    if not names:
        raise SystemExit(f"No outputs in {sr_dir}")
    preds, stats, base = [], [], {"sr_hf_energy": [], "lr_std": []}
    for name in names:
        sr, bic = load_pair(sr_dir / name, test_dir / "test_LR" / name)
        pred = model(sr[None].to(device), bic[None].to(device))[0].float().cpu().numpy()
        rho, e_sr, e_gt = window_stats(luminance(sr_dir / name), luminance(test_dir / "test_HR" / name))
        if pred.shape[-2:] != rho.shape:
            raise ValueError(f"{dataset}/{name}: prediction {pred.shape[-2:]} and targets {rho.shape} differ")
        bic_y = (0.299 * bic[0] + 0.587 * bic[1] + 0.114 * bic[2]).numpy()
        base["lr_std"].append(windows(bic_y, 16).std(-1))
        base["sr_hf_energy"].append(np.log(e_sr + 1e-9))
        preds.append(pred)
        stats.append(np.stack([rho, e_sr, e_gt]))
    preds, stats = np.stack(preds), np.stack(stats)
    valid = stats[:, 1] > MIN_ENERGY
    p = 1 / (1 + np.exp(-preds[:, 0]))
    m = metrics(p[valid], preds[:, 1][valid], stats[:, 0][valid],
                {k: np.stack(v)[valid] for k, v in base.items()})
    m["images"] = len(names)
    return m, {"names": np.array(names), "pred": preds.astype(np.float16), "rho": stats[:, 0], "e_sr": stats[:, 1],
               "e_gt": stats[:, 2]}

def evaluate(model, datasets, device, out_dir=None, **kw):
    model.eval()
    results = {}
    for ds in datasets:
        results[ds], maps = evaluate_dataset(model, ds, device, **kw)
        r = results[ds]
        print(f"{ds}: AUROC {r['auroc']:.3f}, Spearman {r['spearman_p']:+.3f} (rho head {r['spearman_rho']:+.3f}), "
              f"ECE {r['ece']:.3f}, invented {r['invented_frac']:.2f}, baselines "
              + ", ".join(f"{k} {v:.3f}" for k, v in r["baselines"].items()), flush=True)
        if out_dir is not None:
            np.savez_compressed(Path(out_dir) / f"{ds}.npz", **maps)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR", "DIV2K"])
    parser.add_argument("--out_dir", help="Default: <checkpoint folder>/eval_<checkpoint name>")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = ReliabilityHead(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    out = Path(args.out_dir or Path(args.checkpoint).parent / f"eval_{Path(args.checkpoint).stem}")
    out.mkdir(parents=True, exist_ok=True)
    results = evaluate(model, args.datasets, device, out)
    (out / "results.json").write_text(json.dumps({"checkpoint": args.checkpoint, "step": ckpt.get("step"),
                                                  "results": results}, indent=2))
    print(f"Results in {out / 'results.json'}")

if __name__ == "__main__":
    main()
