"""
Cheap test of a learned fusion of the 8 flip/rotation views of FreqOrtho (roadmap: view-fusion): where FreqOrtho
invents detail, does at least one of its views contain the true detail? A fusion network (with or without
segmentation or other inputs computed from the LR) can only select or combine what the views contain; the oracle
selection, which picks per window the view closest to the GT, bounds what any such network can recover.

Per 16x16 window of the HR grid, on luminance, as data_tools/reliability_targets.py: rho_k = correlation of the detail
above 1/8 cycles/pixel of view k with that of the GT (views 1..7 turned back onto the original grid; view 0 = the
FreqOrtho output). Invented windows: those of the FreqOrtho output with e_sr > 1e-5 and rho_0 < 0.2.
    best_other   max over views 1..7 of rho_k (views with negligible detail in the window count as 0)
    recovered    fraction of the invented windows with best_other >= 0.5
Chance level: the maximum of 7 correlations is high even if no view knows the GT. Null: the same maximum, with each
view taken at a random other window of the same image (an independent derangement per view): what the selection
gives when the views carry no information about the GT of that window. Since the views are correlated with each
other, they are fewer than 7 independent draws and this null is on the high side (the test is conservative).
Also reported with the 4 other generative models (PiSA-SR, OSEDiff, FiDeSR, SeeSR) in place of the views, and the
mean rho over all the valid windows of FreqOrtho, of the oracle selection among all 8 views, and of its null.

Kill rule, fixed before the results: on RealSR or DRealSR, recovered - null recovered < 0.10 for the views.

Data layout (--data_root): <dataset>/{sr,hr,tta1..tta7}/<name>.png, and optionally pisasr, osediff, fidesr, seesr.

Usage:
    python view_oracle_probe.py --data_root preset/datasets/reliability_eval --out <results.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from data_tools.reliability_targets import highpass, luminance, windows
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY

RECOVER_RHO, KILL_MARGIN = 0.5, 0.10
VIEWS = [f"tta{k}" for k in range(1, 8)]
MODELS = ["pisasr", "osediff", "fidesr", "seesr"]

def centered_windows(path, window=16, cutoff=1 / 8):
    """(N, window * window) mean-removed windows of the high-passed luminance, and their energy (N,)."""

    w = windows(highpass(luminance(path), cutoff), window)
    w = w.reshape(-1, w.shape[-1])
    w = w - w.mean(-1, keepdims=True)
    return w, (w * w).mean(-1)

def corr(a, e_a, b, e_b):
    """Row-wise correlation; 0 where a has negligible detail."""

    r = (a * b).mean(-1) / np.sqrt(e_a * e_b + 1e-12)
    return np.where(e_a > MIN_ENERGY, r, 0.0)

def image_stats(root, name, rng):
    gt, e_gt = centered_windows(root / "hr" / name)
    sr, e_sr = centered_windows(root / "sr" / name)
    rho0 = corr(sr, e_sr, gt, e_gt)
    valid = e_sr > MIN_ENERGY
    out = {"rho0": rho0[valid], "invented": (rho0 < INVENTED_RHO)[valid]}
    for group, folders in (("views", VIEWS), ("models", MODELS)):
        if not all((root / f).is_dir() for f in folders):   # e.g. no other models on DIV2K
            continue
        real, null = [], []
        for f in folders:
            v, e_v = centered_windows(root / f / name)
            real.append(corr(v, e_v, gt, e_gt))
            q = rng.permutation(len(v))   # random derangement: every window goes elsewhere
            perm = np.empty_like(q)
            perm[q] = np.roll(q, -1)
            null.append(corr(v[perm], e_v[perm], gt, e_gt))
        out[f"best_{group}"] = np.max(real, 0)[valid]
        out[f"null_{group}"] = np.max(null, 0)[valid]
    return out

def summarize(stats):
    cat = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    inv = cat["invented"]
    res = {"windows": int(len(inv)), "invented_frac": float(inv.mean()),
           "mean_rho_sr": float(cat["rho0"].mean())}
    for g in ("views", "models"):
        if f"best_{g}" not in cat:
            continue
        best, null = cat[f"best_{g}"][inv], cat[f"null_{g}"][inv]
        res[g] = {"recovered": float((best >= RECOVER_RHO).mean()), "null_recovered": float((null >= RECOVER_RHO).mean()),
                  "median_best": float(np.median(best)), "median_null": float(np.median(null))}
        res[g]["margin"] = res[g]["recovered"] - res[g]["null_recovered"]
        # oracle selection over all valid windows, FreqOrtho included
        res[g]["mean_rho_oracle"] = float(np.maximum(cat["rho0"], cat[f"best_{g}"]).mean())
        res[g]["mean_rho_oracle_null"] = float(np.maximum(cat["rho0"], cat[f"null_{g}"]).mean())
    return res

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    results = {}
    for ds in args.datasets:
        root = Path(args.data_root) / ds
        stats = [image_stats(root, p.name, rng) for p in sorted((root / "hr").glob("*.png"))]
        results[ds] = r = summarize(stats)
        print(f"== {ds}: {r['windows']} valid windows, invented {r['invented_frac']:.3f}, mean rho of FreqOrtho "
              f"{r['mean_rho_sr']:.3f}")
        for g in [g for g in ("views", "models") if g in r]:
            x = r[g]
            print(f"   {g:6s}: recovered {x['recovered']:.3f} (null {x['null_recovered']:.3f}, margin {x['margin']:+.3f}), "
                  f"median best rho {x['median_best']:.3f} (null {x['median_null']:.3f}); oracle selection mean rho "
                  f"{x['mean_rho_oracle']:.3f} (null {x['mean_rho_oracle_null']:.3f})", flush=True)
    kill = any(r["views"]["margin"] < KILL_MARGIN for r in results.values())
    out = {"results": results, "recover_rho": RECOVER_RHO, "kill_margin": KILL_MARGIN, "kill": kill}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("Verdict (views, recovered - null >= 0.10 on both datasets): " + ("KILL" if kill else "PASS"))
    print(f"Results in {args.out}")

if __name__ == "__main__":
    main()
