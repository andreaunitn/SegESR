"""
The 8 flips and rotations of the LR images, and back: the self-agreement of an SR model across them is a GT-free
reliability score that costs 8 passes of one model (conformal_reliability.py, score agree_tta).

View k (0..7): rotate by 90 degrees k % 4 times (counter-clockwise), then flip left-right if k >= 4. View 0 is the
identity and is not written.

Usage:
    python data_tools/tta_views.py make --lr_dir <LR dir> --out_root <root>          # <root>/t1 ... <root>/t7
    python data_tools/tta_views.py invert --k 3 --sr_dir <SR of view 3> --out_dir <aligned SR>
    python data_tools/tta_views.py mean --dirs <SR> <aligned SR 1> ... <aligned SR 7> --out_dir <mean>   # self-ensemble
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = range(1, 8)

def forward(a, k):
    a = np.rot90(a, k % 4)
    return np.fliplr(a) if k >= 4 else a

def inverse(a, k):
    a = np.fliplr(a) if k >= 4 else a
    return np.rot90(a, -(k % 4))

def pngs(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})

def make(lr_dir, out_root):
    for k in VIEWS:
        out = Path(out_root) / f"t{k}"
        out.mkdir(parents=True, exist_ok=True)
        for p in pngs(lr_dir):
            a = np.asarray(Image.open(p).convert("RGB"))
            Image.fromarray(np.ascontiguousarray(forward(a, k))).save(out / f"{p.stem}.png")

def invert(k, sr_dir, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for p in pngs(sr_dir):
        a = np.asarray(Image.open(p).convert("RGB"))
        Image.fromarray(np.ascontiguousarray(inverse(a, k))).save(Path(out_dir) / f"{p.stem}.png")

def mean(dirs, out_dir):
    """Per image, the pixel mean of the same image in every folder of `dirs`, rounded to 8 bits."""

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for p in pngs(dirs[0]):
        a = np.mean([np.asarray(Image.open(Path(d) / p.name).convert("RGB"), dtype=np.float64) for d in dirs], 0)
        Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8)).save(Path(out_dir) / f"{p.stem}.png")

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--lr_dir", required=True)
    m.add_argument("--out_root", required=True)
    i = sub.add_parser("invert")
    i.add_argument("--k", type=int, required=True, choices=list(VIEWS))
    i.add_argument("--sr_dir", required=True)
    i.add_argument("--out_dir", required=True)
    a = sub.add_parser("mean")
    a.add_argument("--dirs", nargs="+", required=True)
    a.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    if args.cmd == "make":
        make(args.lr_dir, args.out_root)
    elif args.cmd == "mean":
        mean(args.dirs, args.out_dir)
    else:
        invert(args.k, args.sr_dir, args.out_dir)

if __name__ == "__main__":
    main()
