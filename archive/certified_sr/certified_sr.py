"""
Certified SR, cheap test (roadmap: cert-sr): an output whose rate of invented detail is bounded by the user's alpha.

The conformal mask of conformal_reliability.py marks the 16x16 windows of the FreqOrtho output that can be trusted at
risk alpha; here the windows outside the mask are replaced by a conservative output (fallback), with a feathered
transition (Gaussian of sigma FEATHER pixels on the window mask), so that the image itself carries the guarantee:
    certified(t) = a * SR + (1 - a) * fallback,   a = blur(upsample(score <= t)).
The question is whether this beats the obvious global alternative at the same rate of invented detail:
    blend(lambda) = lambda * SR + (1 - lambda) * fallback.

Scores (higher = less trusted), as in conformal_reliability.py: agree_tta (FreqOrtho against itself on the 7 other
flips and rotations), agree_gen4 (against PiSA-SR, OSEDiff, FiDeSR, SeeSR), v0 (the reliability head), random,
oracle (-rho from the GT). Fallbacks: esrnet (Real-ESRNet, a regression model) and tta_mean (mean of the 8 FreqOrtho
views: the detail on which they disagree averages out).

Measured on every output against the GT, per image then averaged: invented = fraction of all the windows with
detail above 1/8 cycles/pixel (e > 1e-5) uncorrelated with the GT (rho < 0.2); true_detail = the same with
rho >= 0.2; LPIPS (AlexNet); PSNR on the luminance. Operating points: kept fraction of the valid windows on a grid
(pooled score quantiles of the dataset), and the conformal thresholds at each alpha (calibrated on all the images of
the dataset: the risk control itself was validated on held-out halves by conformal_reliability.py).

Kill rule, fixed before the results: at alpha = 0.10, with agree_tta, the certified output must have an LPIPS lower
than the global blend at the same measured invented rate (linear interpolation on the blend curve) by at least
MIN_GAIN = 0.01, on both RealSR and DRealSR, for at least one fallback (the same on both). Seams are checked by eye
on the saved examples.

Data layout (--data_root): <dataset>/{sr,hr,bic,esrnet,pisasr,osediff,fidesr,seesr,tta1..tta7}/<name>.png as in
conformal_reliability.py; --maps: <dataset>.npz of test_reliability.py (v0).

Usage (from the repository root, one-step environment: it needs lpips):
    python certified_sr.py --data_root preset/datasets/reliability_eval \
        --maps preset/train_output/reliability_head/v0/eval_best --out preset/train_output/certified_sr/test
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from conformal_reliability import GENERATIVE, crc_threshold, detail_corr
from data_tools.reliability_targets import highpass, luminance, window_stats
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY

ALPHAS = [0.05, 0.10, 0.15, 0.20]
KILL_ALPHA, MIN_GAIN = 0.10, 0.01
SCORES = ["agree_tta", "agree_gen4", "v0", "random", "oracle"]
FALLBACKS = ["esrnet", "tta_mean"]
GRID = [round(q, 2) for q in np.linspace(0, 1, 11)]
FEATHER = 4.0
WINDOW, CUTOFF = 16, 1 / 8

def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255

def luma(x):
    """(3, H, W) -> (H, W), BT.601."""

    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]

def highpass_t(a, cutoff=CUTOFF):
    """Torch version of data_tools.reliability_targets.highpass (2-D, float64)."""

    fy = torch.fft.fftfreq(a.shape[0], device=a.device, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(a.shape[1], device=a.device, dtype=torch.float64)[None, :]
    keep = (fx ** 2 + fy ** 2).sqrt() >= cutoff
    return torch.fft.ifft2(torch.fft.fft2(a.double()) * keep).real

def windows_t(a, window=WINDOW):
    h, w = a.shape[0] // window, a.shape[1] // window
    return a[: h * window, : w * window].reshape(h, window, w, window).transpose(1, 2).reshape(h, w, window * window)

def window_rho(s_hf, g_hf):
    """(rho, e_s) per window of two high-passed luminance images, as window_stats."""

    s, g = windows_t(s_hf), windows_t(g_hf)
    s = s - s.mean(-1, keepdim=True)
    g = g - g.mean(-1, keepdim=True)
    e_s, e_g = (s * s).mean(-1), (g * g).mean(-1)
    return (s * g).mean(-1) / (e_s * e_g + 1e-12).sqrt(), e_s

def gaussian_blur(a, sigma):
    """(1, 1, H, W) -> same, separable Gaussian, replicate padding (a constant image is unchanged)."""

    r = int(math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=a.device, dtype=a.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    a = F.conv2d(F.pad(a, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(a, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))

def composite(sr, fallback, keep, feather=FEATHER):
    """Windows of `keep` (h, w) bool from sr, the rest from fallback; sr/fallback (3, H, W)."""

    a = F.interpolate(keep.to(sr.dtype)[None, None], scale_factor=WINDOW, mode="nearest")
    if feather > 0:
        a = gaussian_blur(a, feather)
    a = F.pad(a, (0, sr.shape[-1] - a.shape[-1], 0, sr.shape[-2] - a.shape[-2]), mode="replicate")[0]
    return a * sr + (1 - a) * fallback

def load_dataset(data_root, maps_dir, dataset, seed=0):
    """Per image: the images (numpy) and the window maps (scores over all windows, valid, rho of the SR)."""

    root = Path(data_root) / dataset
    z = np.load(Path(maps_dir) / f"{dataset}.npz")
    rng = np.random.default_rng(seed)
    images = []
    for i, name in enumerate(z["names"]):
        sr_y, gt_y = luminance(root / "sr" / name), luminance(root / "hr" / name)
        rho, e_sr, _ = window_stats(sr_y, gt_y)
        if not np.allclose(rho, z["rho"][i], atol=1e-4):
            raise ValueError(f"{dataset}/{name}: the SR in {root / 'sr'} is not the one the head was evaluated on")
        valid = e_sr > MIN_ENERGY
        if not valid.any():
            continue
        sr_hf = highpass(sr_y, CUTOFF)
        views = [rgb(root / f"tta{k}" / name) for k in range(1, 8)]
        sr = rgb(root / "sr" / name)
        y = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        scores = {
            "agree_tta": -np.mean([detail_corr(sr_hf, highpass(y(v).astype(np.float64), CUTOFF)) for v in views], 0),
            "agree_gen4": -np.mean([detail_corr(sr_hf, highpass(luminance(root / m / name), CUTOFF))
                                    for m in GENERATIVE], 0),
            "v0": z["pred"][i, 0].astype(np.float64),
            "random": rng.random(rho.shape),
            "oracle": -rho.astype(np.float64),
        }
        images.append({"name": name, "sr": sr, "hr": rgb(root / "hr" / name), "esrnet": rgb(root / "esrnet" / name),
                       "tta_mean": np.mean([sr] + views, 0), "valid": valid, "rho": rho, "scores": scores})
    return images

def thresholds(images, score):
    """Thresholds of the kept-fraction grid (pooled quantiles of the valid windows) and of the conformal masks."""

    s = [img["scores"][score][img["valid"]] for img in images]
    pooled = np.sort(np.concatenate(s))
    grid = {f"keep {q}": (-np.inf if q == 0 else np.inf if q == 1 else float(np.quantile(pooled, q))) for q in GRID}
    inv = [(img["rho"][img["valid"]] < INVENTED_RHO).astype(float) for img in images]
    crc = {f"alpha {a}": float(crc_threshold(s, inv, a)) for a in ALPHAS}
    return {**grid, **crc}

class Measure:
    def __init__(self, device):
        import lpips
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, x, gt, gt_hf):
        x = (x.clamp(0, 1) * 255).round() / 255   # as saved to an 8-bit image
        y, yg = luma(x).double(), luma(gt).double()
        rho, e = window_rho(highpass_t(y), gt_hf)
        valid = e > MIN_ENERGY
        return {"lpips": float(self.lpips(x[None] * 2 - 1, gt[None] * 2 - 1)),
                "psnr": float(-10 * torch.log10(((y - yg) ** 2).mean())),
                "invented": float((valid & (rho < INVENTED_RHO)).double().mean()),
                "true_detail": float((valid & (rho >= INVENTED_RHO)).double().mean())}

def evaluate(images, measure, device, examples=0, example_dir=None):
    """{"certified": {score: {fallback: {point: means}}}, "blend": {fallback: {lambda: means}}, "endpoints": ...}."""

    th = {s: thresholds(images, s) for s in SCORES}
    acc = {}

    def add(key, m):
        a = acc.setdefault(key, {})
        for k, v in m.items():
            a.setdefault(k, []).append(v)

    for i, img in enumerate(images):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).to(device)
        sr, gt = t(img["sr"]), t(img["hr"])
        gt_hf = highpass_t(luma(gt).double())
        valid = torch.from_numpy(img["valid"]).to(device)
        rho_sr = torch.from_numpy(img["rho"]).to(device)
        for fb in FALLBACKS:
            f = t(img[fb])
            for lam in GRID:
                add(("blend", fb, f"lambda {lam}"), measure(lam * sr + (1 - lam) * f, gt, gt_hf))
            for s in SCORES:
                score = torch.from_numpy(img["scores"][s]).to(device)
                for point, thr in th[s].items():
                    keep = (score <= thr) | ~valid
                    out = composite(sr, f, keep)
                    m = measure(out, gt, gt_hf)
                    m["kept"] = float(keep[valid].double().mean())
                    m["risk_sr"] = float((keep & valid & (rho_sr < INVENTED_RHO)).double().sum() / valid.sum())
                    add(("certified", s, fb, point), m)
                    if i < examples and s == "agree_tta" and point == f"alpha {KILL_ALPHA}":
                        stem = Path(img["name"]).stem
                        save = lambda a, p: Image.fromarray((a.clamp(0, 1) * 255).round().byte()
                                                            .permute(1, 2, 0).cpu().numpy()).save(p)
                        save(out, example_dir / f"{stem}_certified_{fb}.png")
                        save(keep.float()[None].repeat(3, 1, 1), example_dir / f"{stem}_mask.png")
                        if fb == FALLBACKS[0]:
                            save(sr, example_dir / f"{stem}_sr.png")
                            save(gt, example_dir / f"{stem}_hr.png")
        if (i + 1) % 20 == 0:
            print(f"   {i + 1}/{len(images)}", flush=True)
    out = {"certified": {}, "blend": {}, "thresholds": th}
    for key, a in acc.items():
        means = {k: float(np.mean(v)) for k, v in a.items()}
        if key[0] == "blend":
            out["blend"].setdefault(key[1], {})[key[2]] = means
        else:
            out["certified"].setdefault(key[1], {}).setdefault(key[2], {})[key[3]] = means
    return out

def gain(res, score, fb, alpha):
    """LPIPS of the global blend at the invented rate of the certified output minus the LPIPS of the certified output
    (positive = certified better), and that invented rate."""

    c = res["certified"][score][fb][f"alpha {alpha}"]
    b = sorted((v["invented"], v["lpips"]) for v in res["blend"][fb].values())
    inv, lp = np.array([p[0] for p in b]), np.array([p[1] for p in b])
    if not inv[0] <= c["invented"] <= inv[-1]:
        return float("nan"), c["invented"]
    return float(np.interp(c["invented"], inv, lp) - c["lpips"]), c["invented"]

def verdict(results):
    out = {fb: {ds: gain(r, "agree_tta", fb, KILL_ALPHA)[0] for ds, r in results.items()} for fb in FALLBACKS}
    passed = [fb for fb, g in out.items() if all(v >= MIN_GAIN for v in g.values())]
    return {"gain": out, "alpha": KILL_ALPHA, "min_gain": MIN_GAIN, "passed_fallbacks": passed, "kill": not passed}

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--maps", required=True, help="Folder with the <dataset>.npz of test_reliability.py.")
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR"])
    parser.add_argument("--examples", type=int, default=6, help="Images per dataset saved at alpha 0.10.")
    parser.add_argument("--out", required=True, help="Output folder.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    measure = Measure(device)
    results = {}
    for ds in args.datasets:
        print(f"== {ds}: loading", flush=True)
        images = load_dataset(args.data_root, args.maps, ds)
        (out / "examples" / ds).mkdir(parents=True, exist_ok=True)
        results[ds] = evaluate(images, measure, device, args.examples, out / "examples" / ds)
        r = results[ds]
        for fb in FALLBACKS:
            ends = r["blend"][fb]
            print(f"   SR alone: invented {ends['lambda 1.0']['invented']:.3f}, LPIPS {ends['lambda 1.0']['lpips']:.4f}, "
                  f"PSNR {ends['lambda 1.0']['psnr']:.2f}; {fb} alone: invented {ends['lambda 0.0']['invented']:.3f}, "
                  f"LPIPS {ends['lambda 0.0']['lpips']:.4f}, PSNR {ends['lambda 0.0']['psnr']:.2f}")
            for s in SCORES:
                for a in ALPHAS:
                    c = r["certified"][s][fb][f"alpha {a}"]
                    g, _ = gain(r, s, fb, a)
                    print(f"   {fb:8s} {s:10s} alpha {a}: kept {c['kept']:.3f}, invented {c['invented']:.3f}, "
                          f"LPIPS {c['lpips']:.4f} (gain over blend {g:+.4f}), PSNR {c['psnr']:.2f}, "
                          f"true detail {c['true_detail']:.3f}", flush=True)
    v = verdict(results)
    (out / "results.json").write_text(json.dumps({"results": results, "verdict": v}, indent=2))
    print("Verdict at alpha 0.10 (agree_tta, LPIPS gain over the global blend): "
          + "; ".join(f"{fb} " + ", ".join(f"{ds} {g:+.4f}" for ds, g in d.items()) for fb, d in v["gain"].items())
          + (" -> KILL" if v["kill"] else f" -> PASS ({', '.join(v['passed_fallbacks'])})"))
    print(f"Results in {out / 'results.json'}")

if __name__ == "__main__":
    main()
