"""
Targets of the reliability maps: how much of the detail an SR model generates above the Nyquist frequency of the LR
matches the ground truth, per window.

For each image, on luminance, both the SR output and the GT are high-passed above `cutoff` cycles/pixel of the HR
(1/8 = Nyquist of an x4 LR: what the LR cannot contain), then split into `window` x `window` windows. Per window:
    rho   = correlation of the two high-passed signals (1: the detail is the true one, ~0: invented)
    e_sr  = mean energy of the high-passed SR (windows with negligible energy have no meaningful rho)
    e_gt  = mean energy of the high-passed GT
saved as <out_dir>/<stem>.npy, float16 array (3, H/window, W/window) = (rho, e_sr, e_gt).
Numpy and PIL only (it runs in the SegESR environment and on any machine).

Usage:
    python data_tools/reliability_targets.py --sr_dir preset/datasets/train_datasets/LSDIR/sr_freqortho \
        --gt_dir preset/datasets/train_datasets/LSDIR/gt --out_dir preset/datasets/train_datasets/LSDIR/reliability
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

def luminance(path):
    """BT.601 luminance in [0, 1] of an image file."""

    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]

def highpass(a, cutoff):
    """The part of a 2-D signal above `cutoff` cycles/pixel (radial frequency, ideal filter via FFT)."""

    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    keep = np.sqrt(fx ** 2 + fy ** 2) >= cutoff
    return np.real(np.fft.ifft2(np.fft.fft2(a) * keep))

def windows(a, window):
    """(H/window, W/window, window*window) view of the windows of a (the last partial row/column is dropped)."""

    h, w = a.shape[0] // window, a.shape[1] // window
    return a[: h * window, : w * window].reshape(h, window, w, window).swapaxes(1, 2).reshape(h, w, window * window)

def window_stats(sr, gt, window=16, cutoff=1 / 8):
    """(rho, e_sr, e_gt) per window for two luminance images of the same size, as float32 arrays."""

    if sr.shape != gt.shape:
        raise ValueError(f"SR {sr.shape} and GT {gt.shape} differ in size")
    s = windows(highpass(sr, cutoff), window)
    g = windows(highpass(gt, cutoff), window)
    s = s - s.mean(-1, keepdims=True)
    g = g - g.mean(-1, keepdims=True)
    e_s, e_g = (s * s).mean(-1), (g * g).mean(-1)
    rho = (s * g).mean(-1) / np.sqrt(e_s * e_g + 1e-12)
    return rho.astype(np.float32), e_s.astype(np.float32), e_g.astype(np.float32)

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--sr_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=1 / 8, help="Cycles/pixel of the HR (1/8: Nyquist of an x4 LR).")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    names = sorted(p.name for p in Path(args.sr_dir).glob("*.png"))
    missing_gt = [n for n in names if not (Path(args.gt_dir) / n).exists()]
    if missing_gt:
        raise SystemExit(f"{len(missing_gt)} outputs have no GT in {args.gt_dir}, e.g. {missing_gt[:3]}")
    done = 0
    for i, name in enumerate(names):
        out = Path(args.out_dir) / f"{Path(name).stem}.npy"
        if args.skip_existing and out.exists():
            continue
        stats = window_stats(luminance(Path(args.sr_dir) / name), luminance(Path(args.gt_dir) / name),
                             args.window, args.cutoff)
        np.save(f"{out}.tmp.npy", np.stack(stats).astype(np.float16))
        os.replace(f"{out}.tmp.npy", out)
        done += 1
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    print(f"Targets of {done} images written to {args.out_dir} ({len(names)} outputs)")

if __name__ == "__main__":
    main()
