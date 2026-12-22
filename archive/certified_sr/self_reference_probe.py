"""
Cheap test of the "self-reference" direction: does the LR image itself contain, at 4x larger scale elsewhere, the true
detail that a generative SR model invents?

For each 16x16 window of the HR grid (4x4 LR pixels), the descriptor is its LR neighbourhood of 8x8 pixels (2 pixels
of context on each side), mean-removed and contrast-normalized. Candidates: every 32x32 patch of the same LR image
(stride 1, the 8 flips and rotations), box-downscaled by 4 to 8x8 and normalized the same way. The best candidate
(smallest distance) is a guess of the window at HR resolution: its central 16x16 LR pixels, used as HR pixels. Only
the LR is used to choose it.

Evaluation against the GT, on the windows with non-negligible SR detail (as the reliability targets):
    rho_ref   correlation of the detail above 1/8 cycles/pixel (HR grid) of the guess with that of the GT;
    rho_sr    the same for FreqOrtho (data_tools/reliability_targets.py), rho_bic for the bicubic LR;
    best-of-k the best rho_ref among the k best candidates: an upper bound if the choice among them were perfect.
The detail of the guess is the high-passed LR (cutoff 1/8 of its own grid) cropped to the 16x16 patch.

Kill rule, fixed before the results: on RealSR and DRealSR, among the invented windows of FreqOrtho (rho_sr < 0.2),
less than 10% have rho_ref >= 0.5 with the best candidate, or the median rho_ref over all windows is below 0.35
(the coherence of the current models above 1/8).

Data layout (--data_root): <dataset>/{lr,hr,sr,bic}/<name>.png (sr = FreqOrtho outputs).

Usage:
    python self_reference_probe.py --data_root <root> --out <results.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from data_tools.reliability_targets import highpass, luminance, window_stats, windows
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY

SCALE, WIN_LR, CTX = 4, 4, 2              # window of 4x4 LR pixels (16x16 HR), 2 LR pixels of context per side
DESC = WIN_LR + 2 * CTX                    # descriptor side: 8 LR pixels
PATCH = DESC * SCALE                       # candidate side in the LR: 32 pixels
KILL_FRAC, KILL_RHO, MIN_MEDIAN = 0.10, 0.5, 0.35

def normalize(d):
    d = d - d.mean(-1, keepdims=True)
    return d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-6)

def views(a):
    out = []
    for k in range(8):
        v = np.rot90(a, k % 4)
        out.append(np.ascontiguousarray(np.fliplr(v) if k >= 4 else v))
    return out

def candidates(lr_y, lr_hf):
    """Descriptors (n, DESC*DESC) and detail patches (n, 16, 16) of every PATCH x PATCH patch, 8 views each."""

    descs, details = [], []
    for y, hf in zip(views(lr_y), views(lr_hf)):
        p = np.lib.stride_tricks.sliding_window_view(y, (PATCH, PATCH))          # (H', W', 32, 32)
        h = np.lib.stride_tricks.sliding_window_view(hf, (PATCH, PATCH))
        small = p.reshape(*p.shape[:2], DESC, SCALE, DESC, SCALE).mean((3, 5))  # box downscale to 8x8
        descs.append(small.reshape(-1, DESC * DESC))
        c0, c1 = CTX * SCALE, CTX * SCALE + WIN_LR * SCALE
        details.append(h[:, :, c0:c1, c0:c1].reshape(-1, WIN_LR * SCALE, WIN_LR * SCALE))
    return normalize(np.concatenate(descs)).astype(np.float32), np.concatenate(details).astype(np.float32)

def window_descriptors(lr_y):
    """Descriptor of every window of the HR grid (row-major), the LR padded by reflection for the context."""

    pad = np.pad(lr_y, CTX, mode="reflect")
    d = np.lib.stride_tricks.sliding_window_view(pad, (DESC, DESC))[::WIN_LR, ::WIN_LR]
    return normalize(d.reshape(-1, DESC * DESC)).astype(np.float32), d.shape[:2]

def corr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1) + 1e-12)

def image(root, name, k=5, chunk=256):
    lr = luminance(root / "lr" / name)
    hr, sr, bic = luminance(root / "hr" / name), luminance(root / "sr" / name), luminance(root / "bic" / name)
    rho_sr, e_sr, e_gt = window_stats(sr, hr)
    rho_bic, _, _ = window_stats(bic, hr)
    cd, cdet = candidates(lr, highpass(lr, 1 / 8))
    wd, grid = window_descriptors(lr)
    if grid != rho_sr.shape:
        raise ValueError(f"{name}: window grid {grid} and targets {rho_sr.shape} differ")
    gt_hf = windows(highpass(hr, 1 / 8), WIN_LR * SCALE).reshape(-1, (WIN_LR * SCALE) ** 2)
    top = np.empty((len(wd), k), dtype=np.int64)
    sim = np.empty((len(wd), k), dtype=np.float32)
    for i in range(0, len(wd), chunk):
        s = wd[i:i + chunk] @ cd.T                                   # cosine similarity of normalized descriptors
        idx = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(s, idx, 1), axis=1)
        top[i:i + chunk] = np.take_along_axis(idx, order, 1)
        sim[i:i + chunk] = np.take_along_axis(s, top[i:i + chunk], 1)
    rho_k = np.stack([corr(cdet[top[:, j]].reshape(len(wd), -1), gt_hf) for j in range(k)], 1)
    valid = (e_sr > MIN_ENERGY).reshape(-1)
    return {"rho_ref": rho_k[valid, 0], "rho_best_k": rho_k[valid].max(1), "sim": sim[valid, 0],
            "rho_sr": rho_sr.reshape(-1)[valid], "rho_bic": rho_bic.reshape(-1)[valid]}

def summarize(r):
    inv = r["rho_sr"] < INVENTED_RHO
    out = {"windows": int(len(inv)), "invented_frac": float(inv.mean())}
    for key in ("rho_ref", "rho_best_k", "rho_sr", "rho_bic"):
        out[f"median_{key}"] = float(np.median(r[key]))
    out["invented_ref_ge_0.5"] = float((r["rho_ref"][inv] >= KILL_RHO).mean())
    out["invented_best_k_ge_0.5"] = float((r["rho_best_k"][inv] >= KILL_RHO).mean())
    out["ref_beats_sr_by_0.3"] = float((r["rho_ref"] > r["rho_sr"] + 0.3).mean())
    # Does the match similarity tell when the guess is good? (rho_ref of the 10% most similar matches)
    top = r["sim"] >= np.quantile(r["sim"], 0.9)
    out["median_rho_ref_top10_sim"] = float(np.median(r["rho_ref"][top]))
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = {}
    for ds in args.datasets:
        root = Path(args.data_root) / ds
        per = [image(root, p.name) for p in sorted((root / "hr").glob("*.png"))]
        r = {k: np.concatenate([p[k] for p in per]) for k in per[0]}
        results[ds] = summarize(r)
        s = results[ds]
        print(f"== {ds}: {s['windows']} windows, invented {s['invented_frac']:.2f}; median rho: self-reference "
              f"{s['median_rho_ref']:.3f} (best of 5 {s['median_rho_best_k']:.3f}), FreqOrtho {s['median_rho_sr']:.3f}, "
              f"bicubic {s['median_rho_bic']:.3f}; invented windows with rho_ref >= 0.5: {s['invented_ref_ge_0.5']:.3f} "
              f"(best of 5 {s['invented_best_k_ge_0.5']:.3f}); top-10% similarity median rho_ref "
              f"{s['median_rho_ref_top10_sim']:.3f}", flush=True)
    kill = any(s["invented_ref_ge_0.5"] < KILL_FRAC or s["median_rho_ref"] < MIN_MEDIAN for s in results.values())
    results["verdict"] = {"kill": kill, "min_frac": KILL_FRAC, "rho": KILL_RHO, "min_median": MIN_MEDIAN}
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("Verdict: " + ("KILL" if kill else "PASS") + f"; results in {args.out}")

if __name__ == "__main__":
    main()
