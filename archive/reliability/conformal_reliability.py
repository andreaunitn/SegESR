"""
Conformal masks of trusted detail (docs/reliability_maps_plan.md, section 5, step 2): how much of an SR output can be
certified as "not invented" at a given risk alpha, with the reliability head v0 against GT-free alternatives.

Windows 16x16 of the HR grid, the same targets as the head (data_tools/reliability_targets.py): rho = correlation of
the SR and GT detail above 1/8 cycles/pixel, "invented" if rho < 0.2; only windows with non-negligible SR detail
(e_sr > 1e-5: the others contain no generated detail). Each score ranks the windows from most to least trusted
(low score = trusted); the mask of an image is the set of its windows with score <= t. Loss of an image:
    L_i(t) = fraction of its valid windows that are in the mask AND invented,
non-decreasing in t and bounded by 1. Conformal risk control (Angelopoulos et al. 2024, the procedure of Adame et
al. 2025) picks on n calibration images the largest t with (sum_i L_i(t) + 1) / (n + 1) <= alpha, so that on new
images of the same distribution E[L(t)] <= alpha. Reported on the test images: mask size (fraction of the valid
windows that are trusted) and the empirical risk.

Scores (higher = less trusted):
    v0           P(invented) of the reliability head v0 (maps saved by test_reliability.py)
    agree_gen4   minus the mean detail correlation of FreqOrtho with PiSA-SR, OSEDiff, FiDeSR and SeeSR (5 models run)
    agree_all5   the same plus Real-ESRNet (6 models run)
    agree_tta    minus the mean detail correlation of FreqOrtho with itself on the 7 other flips and rotations of the
                 LR (8 passes of one model; data_tools/tta_views.py), when <dataset>/tta1 ... tta7 exist
    lr_std, sr_hf_energy   trivial GT-free indicators, sign chosen on the calibration images
    combo_gen4, combo_all5   logistic regression of [logit v0, agree_*] fitted on the calibration images: are the
                 head and the agreement of the models complementary?
    random       uniform scores: the floor
    oracle       -rho from the GT: the ceiling

With --sinsr, the baseline of Adame et al. 2025 on its own model: SinSR sample 0 is the certified output (as in their
code), its rho and windows computed the same way, scores from the 9 samples (<dataset>/sinsr/s<m>):
    var_lab      their score: per-pixel variance across the samples in Lab (scaled to [0, 1] as in their code),
                 mean of the 3 channels, mean over the window
    var_hf       variance across the samples of the luminance detail above 1/8 cycles/pixel, mean over the window
Kill rule of this comparison, fixed before the results: at alpha = 0.10 within-dataset, the mask of FreqOrtho + v0 is
smaller than the best SinSR mask (better of var_lab and var_hf) on RealSR or DRealSR.

With --target <model> (and --head <checkpoint>): the certified output is another generator's (<dataset>/<model>),
the head v0 (trained on FreqOrtho outputs only) is run on it zero-shot, and the agreement scores use the other
generators with FreqOrtho in place of the target. Transfer rule, fixed before the results: the head transfers if the
kill rule below passes on both datasets for at least 3 of the 4 generative models.

Splits: within each dataset, `--splits` random halves (calibration / test); across datasets, calibration on one and
test on the other (validity under distribution shift).

Kill rule, fixed before the results: at alpha = 0.10, within-dataset, on RealSR or DRealSR,
    v0 mask size - best trivial mask size < 0.05,  or
    (v0 - random) / (oracle - random) < 0.4   (share of the headroom between floor and ceiling).

Complementarity (decided before the results): the combination must beat the better of v0 and the agreement by at
least 0.03 of mask size at alpha = 0.10 on both datasets, otherwise teaching the agreement to the head is not worth it.

Data layout (--data_root): <dataset>/{sr,hr,bic,<model>...}/<name>.png, sr = FreqOrtho outputs, bic = bicubic LR, one folder per other
model, tta<k> = FreqOrtho on view k turned back (optional); --maps: <dataset>.npz of test_reliability.py (names, pred, rho, e_sr).

Usage:
    python conformal_reliability.py --data_root <root> --maps preset/train_output/reliability_head/v0/eval_best \
        --out preset/train_output/reliability_head/v0/conformal.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_tools.reliability_targets import highpass, luminance, window_stats, windows
from segesr.reliability.head import INVENTED_RHO, MIN_ENERGY, auroc

GENERATIVE = ["pisasr", "osediff", "fidesr", "seesr"]
ALPHAS = [0.05, 0.10, 0.15, 0.20]
KILL_ALPHA, MIN_OVER_TRIVIAL, MIN_HEADROOM = 0.10, 0.05, 0.4
TRIVIAL = ["lr_std", "sr_hf_energy"]
MIN_COMBO_GAIN = 0.03

def logistic_fit(x, y, steps=25, l2=1e-6):
    """Weights (with the bias last) of a logistic regression, Newton's method. x: (n, d), y: (n,) in {0, 1}."""

    x = np.c_[x, np.ones(len(x))]
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w)))
        grad = x.T @ (p - y) + l2 * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    return w

def combo_features(img, agree):
    v0 = np.clip(img["v0"], 1e-6, 1 - 1e-6)
    return np.c_[np.log(v0 / (1 - v0)), img[agree]]

def detail_corr(a_hf, b_hf, window=16):
    """Per-window correlation of two high-passed luminance images."""

    a, b = windows(a_hf, window), windows(b_hf, window)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).mean(-1) / np.sqrt((a * a).mean(-1) * (b * b).mean(-1) + 1e-12)

def rgb_to_lab(rgb):
    """sRGB in [0, 1] (..., 3) -> CIE Lab (D65), scaled as in the code of Adame et al.: L / 100, a / 254 + 0.5, b / 254 + 0.5."""

    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = lin @ np.array([[0.412453, 0.357580, 0.180423],
                          [0.212671, 0.715160, 0.072169],
                          [0.019334, 0.119193, 0.950227]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab = np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
    return lab / np.array([100, 254, 254]) + np.array([0, 0.5, 0.5])

def load_sinsr(data_root, dataset, samples=9):
    """Per image of <dataset>/hr: valid windows of SinSR sample 0 with the scores var_lab, var_hf (see the docstring)."""

    root = Path(data_root) / dataset
    images = []
    for p in sorted((root / "hr").glob("*.png")):
        paths = [root / "sinsr" / f"s{m}" / p.name for m in range(samples)]
        rgb = np.stack([np.asarray(Image.open(q).convert("RGB"), dtype=np.float64) / 255 for q in paths])
        y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        rho, e_sr, _ = window_stats(y[0], luminance(p))
        var_lab = rgb_to_lab(rgb).var(0).mean(-1)
        var_hf = np.stack([highpass(a, 1 / 8) for a in y]).var(0)
        valid = e_sr > MIN_ENERGY
        if not valid.any():
            continue
        images.append({"rho": rho[valid].astype(np.float64),
                       "var_lab": windows(var_lab, 16).mean(-1)[valid], "var_hf": windows(var_hf, 16).mean(-1)[valid]})
    return images

def agreement_models(target):
    """The 4 generative models the target is compared with: FreqOrtho ("sr") takes the place of the target."""

    return [m for m in GENERATIVE + ["sr"] if m != target][:4]

def head_logits(model, sr_path, lr_path):
    """Logit of "invented" of the head on one image, (h, w)."""

    import torch
    from segesr.reliability.data import load_pair

    sr, bic = load_pair(sr_path, lr_path)
    with torch.no_grad():
        return model(sr[None], bic[None])[0, 0].double().numpy()

def load_dataset(data_root, maps_dir, dataset, others, target="sr", model=None):
    """Per image: dict of window arrays over its valid windows (scores, rho). With `model`, the head is run on the
    target here; otherwise its maps are read from <maps_dir>/<dataset>.npz (FreqOrtho only)."""

    root = Path(data_root) / dataset
    gen = agreement_models(target)
    others = [m for m in others if m != target] + (["sr"] if target != "sr" else [])
    if model is None:
        z = np.load(Path(maps_dir) / f"{dataset}.npz")
        names, logits = z["names"], z["pred"][:, 0].astype(np.float64)
    else:
        names = sorted(p.name for p in (root / "hr").glob("*.png"))
        logits = [head_logits(model, root / target / n, root / "lr" / n) for n in names]
    images = []
    for i, name in enumerate(names):
        sr, gt = luminance(root / target / name), luminance(root / "hr" / name)
        rho, e_sr, _ = window_stats(sr, gt)
        if model is None and not np.allclose(rho, z["rho"][i], atol=1e-4):
            raise ValueError(f"{dataset}/{name}: the SR in {root / target} is not the one the head was evaluated on")
        sr_hf = highpass(sr, 1 / 8)
        agree = {m: detail_corr(sr_hf, highpass(luminance(root / m / name), 1 / 8)) for m in others}
        lr_std = windows(luminance(root / "bic" / name), 16).std(-1)   # LR upscaled with bicubic to the HR grid
        valid = e_sr > MIN_ENERGY
        if not valid.any():   # flat output (e.g. DRealSR sony_189 for some models): nothing generated to certify
            continue
        s = {
            "v0": 1 / (1 + np.exp(-logits[i])),
            "agree_gen4": -np.mean([agree[m] for m in gen], 0),
            "lr_std": lr_std,
            "sr_hf_energy": np.log(e_sr + 1e-9),
        }
        if "esrnet" in others:
            s["agree_all5"] = -np.mean([agree[m] for m in others], 0)
        tta = [root / f"tta{k}" / name for k in range(1, 8)]
        if target == "sr" and all(p.exists() for p in tta):
            s["agree_tta"] = -np.mean([detail_corr(sr_hf, highpass(luminance(p), 1 / 8)) for p in tta], 0)
        images.append({"rho": rho[valid].astype(np.float64), **{k: v[valid].astype(np.float64) for k, v in s.items()}})
    return images

def crc_threshold(scores, invented, alpha):
    """Largest t (inf if all, -inf if none) with (sum_i L_i(t) + 1) / (n + 1) <= alpha.
    scores, invented: lists of per-image 1-D arrays."""

    n = len(scores)
    s = np.concatenate(scores)
    w = np.concatenate([inv / len(inv) for inv in invented])      # each window weighs 1/|V_i| if invented, else 0
    order = np.argsort(s, kind="stable")
    s, risk = s[order], np.cumsum(w[order])                      # risk[k] = sum_i L_i(s[k])
    last = np.r_[s[1:] != s[:-1], True]                          # a threshold includes every tie of its value
    ok = last & ((risk + 1) / (n + 1) <= alpha)
    if not ok.any():
        return -np.inf
    k = np.flatnonzero(ok)[-1]
    return np.inf if k == len(s) - 1 else s[k]

def evaluate(cal, test, method, alpha, rng):
    """(mean mask size, mean risk) on the test images of a mask calibrated on the calibration images."""

    def score(img, sign=1.0):
        if method.startswith("combo_"):
            return combo_features(img, agree) @ w[:-1]
        if method == "random":
            return rng.random(len(img["rho"]))
        if method == "oracle":
            return -img["rho"]
        return sign * img[method]

    sign = 1.0
    if method.startswith("combo_"):   # fitted on the calibration images only
        agree = "agree_" + method.split("_", 1)[1]
        w = logistic_fit(np.concatenate([combo_features(i, agree) for i in cal]),
                         np.concatenate([i["rho"] for i in cal]) < INVENTED_RHO)
    if method in TRIVIAL:   # orientation chosen on the calibration images only
        a = auroc(np.concatenate([i[method] for i in cal]), np.concatenate([i["rho"] for i in cal]) < INVENTED_RHO)
        sign = 1.0 if a >= 0.5 else -1.0
    t = crc_threshold([score(i, sign) for i in cal], [(i["rho"] < INVENTED_RHO).astype(float) for i in cal], alpha)
    size, risk = [], []
    for img in test:
        m = score(img, sign) <= t
        size.append(m.mean())
        risk.append((m & (img["rho"] < INVENTED_RHO)).mean())
    return float(np.mean(size)), float(np.mean(risk))

def run(data, methods, splits, seed=0):
    rng = np.random.default_rng(seed)
    out = {"within": {}, "across": {}}
    for ds, images in data.items():
        res = {m: {a: [] for a in ALPHAS} for m in methods}
        for _ in range(splits):
            perm = rng.permutation(len(images))
            cal, test = [images[i] for i in perm[: len(images) // 2]], [images[i] for i in perm[len(images) // 2:]]
            for m in methods:
                for a in ALPHAS:
                    res[m][a].append(evaluate(cal, test, m, a, rng))
        out["within"][ds] = {m: {str(a): {"size": float(np.mean([r[0] for r in v])),
                                          "size_std": float(np.std([r[0] for r in v])),
                                          "risk": float(np.mean([r[1] for r in v]))}
                                 for a, v in res[m].items()} for m in methods}
    names = list(data)
    for cal_ds in names:
        for test_ds in names:
            if cal_ds != test_ds:
                out["across"][f"{cal_ds}->{test_ds}"] = {
                    m: {str(a): dict(zip(("size", "risk"), evaluate(data[cal_ds], data[test_ds], m, a, rng)))
                        for a in ALPHAS} for m in methods}
    return out

def verdict(within):
    a = str(KILL_ALPHA)
    out = {}
    for ds, r in within.items():
        v0, rnd, orc = r["v0"][a]["size"], r["random"][a]["size"], r["oracle"][a]["size"]
        trivial = max(r[m][a]["size"] for m in TRIVIAL)
        out[ds] = {"over_trivial": v0 - trivial, "headroom": (v0 - rnd) / (orc - rnd)}
        if "combo_gen4" in r:
            out[ds]["combo_gain"] = r["combo_gen4"][a]["size"] - max(v0, r["agree_gen4"][a]["size"])
    kill = any(o["over_trivial"] < MIN_OVER_TRIVIAL or o["headroom"] < MIN_HEADROOM for o in out.values())
    result = {"datasets": out, "alpha": KILL_ALPHA, "min_over_trivial": MIN_OVER_TRIVIAL,
              "min_headroom": MIN_HEADROOM, "kill": kill}
    if all("combo_gain" in o for o in out.values()):
        result["complementary"] = all(o["combo_gain"] >= MIN_COMBO_GAIN for o in out.values())
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--maps", help="Folder with the <dataset>.npz of test_reliability.py (target sr).")
    parser.add_argument("--target", default="sr", help="Folder of the certified output; another model needs --head.")
    parser.add_argument("--head", help="Checkpoint of the head, run here on the target (CPU).")
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR"])
    parser.add_argument("--others", nargs="+", default=GENERATIVE + ["esrnet"])
    parser.add_argument("--splits", type=int, default=200)
    parser.add_argument("--sinsr", action="store_true", help="Also the SinSR baseline (<dataset>/sinsr/s0 ... s8).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = None
    if args.head:
        import torch
        from segesr.reliability.head import ReliabilityHead
        ckpt = torch.load(args.head, map_location="cpu")
        model = ReliabilityHead(**ckpt["config"]).eval()
        model.load_state_dict(ckpt["model"])
    elif args.target != "sr" or not args.maps:
        parser.error("--head is needed without --maps or with a --target other than sr")
    data = {ds: load_dataset(args.data_root, args.maps, ds, args.others, args.target, model) for ds in args.datasets}
    all5 = "esrnet" in args.others
    methods = (["v0", "agree_gen4"] + (["agree_all5"] if all5 else []) + ["combo_gen4"] + (["combo_all5"] if all5 else [])
               + TRIVIAL + ["random", "oracle"])
    if all("agree_tta" in img for images in data.values() for img in images):
        methods.insert(methods.index("combo_gen4"), "agree_tta")
    result = run(data, methods, args.splits)
    result["target"] = args.target
    result["verdict"] = verdict(result["within"])
    if args.sinsr:
        sinsr = {ds: load_sinsr(args.data_root, ds) for ds in args.datasets}
        result["sinsr"] = run(sinsr, ["var_lab", "var_hf", "random", "oracle"], args.splits)
        a = str(KILL_ALPHA)
        vs = {ds: {"v0": result["within"][ds]["v0"][a]["size"],
                   "sinsr": max(result["sinsr"]["within"][ds][m][a]["size"] for m in ("var_lab", "var_hf"))}
              for ds in args.datasets}
        result["vs_sinsr"] = {"datasets": vs, "alpha": KILL_ALPHA, "kill": any(v["v0"] < v["sinsr"] for v in vs.values())}
    Path(args.out).write_text(json.dumps(result, indent=2))
    for ds, r in result["within"].items():
        print(f"== {ds} (calibration/test halves, {args.splits} splits): mask size (risk) per alpha")
        for m in methods:
            print(f"   {m:13s}" + "".join(f"  a={a}: {r[m][str(a)]['size']:.3f} ({r[m][str(a)]['risk']:.3f})" for a in ALPHAS))
    for k, r in result["across"].items():
        print(f"== {k}: v0 " + "  ".join(f"a={a}: {r['v0'][str(a)]['size']:.3f} ({r['v0'][str(a)]['risk']:.3f})"
                                         for a in ALPHAS))
    v = result["verdict"]
    print("Verdict at alpha 0.10: " + ", ".join(f"{ds} +{o['over_trivial']:.3f} over trivial, headroom {o['headroom']:.2f}"
                                               for ds, o in v["datasets"].items()) + (" -> KILL" if v["kill"] else " -> PASS"))
    if "complementary" in v:
        print("Complementarity at alpha 0.10 (combo_gen4 - max(v0, agree_gen4)): "
              + ", ".join(f"{ds} {o['combo_gain']:+.3f}" for ds, o in v["datasets"].items())
              + (" -> complementary" if v["complementary"] else f" -> not complementary (< {MIN_COMBO_GAIN})"))
    if args.sinsr:
        for ds, r in result["sinsr"]["within"].items():
            print(f"== SinSR on {ds} (sample 0 certified, 9 samples): mask size (risk) per alpha")
            for m in ("var_lab", "var_hf", "random", "oracle"):
                print(f"   {m:13s}" + "".join(f"  a={a}: {r[m][str(a)]['size']:.3f} ({r[m][str(a)]['risk']:.3f})"
                                           for a in ALPHAS))
        v = result["vs_sinsr"]
        print("FreqOrtho + v0 against SinSR at alpha 0.10: " + ", ".join(
            f"{ds} {o['v0']:.3f} vs {o['sinsr']:.3f}" for ds, o in v["datasets"].items()) + (" -> KILL" if v["kill"] else " -> PASS"))
    print(f"Results in {args.out}")

if __name__ == "__main__":
    main()
