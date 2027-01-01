"""
Cheap test of TinySR as base of the binary recipe (roadmap: binary-tinysr), before the full recipe.

TinySR is an MMDiT (12 transformer blocks of SD3, pruned): it has no high-resolution blocks, so the rule of mix_hr
(keep the HR blocks in full precision) has no direct analog. The test picks the kept blocks from the data, as
binary-sens picked the groups of mix_hr, and checks a short training as binary-adcsr did.

reproduce  The adapter (segesr/tinysr.py, fp16 as the official test, plus the official AdaIN colour fix) against the
           official outputs (preset/datasets/output/tinysr/RealSR/sample00) on the first N_REPRO RealSR images: PSNR.
groups     The full-precision TinySR against itself with one group at a time at 1 bit (alpha * sign of the original
           weights, as at step 0 of train.py) on the validation images of train.py (the last 64 LSDIR stems): LPIPS and
           PSNR against the full-precision output. Configurations: block0..block11, the types attn1 (self-attention)
           and ff (feed-forward), ends (everything at 1 bit but block0 and the last block), all. Writes keep.txt, the
           KEEP blocks with the largest LPIPS against FP (about 1/6 of the binarizable weights, as mix_hr keeps 16%).
report     The rules, fixed before the results:
           reproduction  mean PSNR of the adapter against the official outputs >= MIN_PSNR (the official test tiles
                         the VAE decoder, the adapter does not);
           test          LPIPS against FP at step 2000 of the short training (2000 steps, keep.txt in full precision,
                         the loss and settings of the short test of binary-adcsr) <= MAX_LPIPS_2K (the rule of
                         binary-adcsr; FreqOrtho 0.144, OSEDiff 0.146, AdcSR 0.064): PASSED -> full recipe (30 000
                         steps, W8A8, featloss); otherwise FAILED -> the direction stops;
           W8A8          (binary/make_lowbit.py --configs w8a8 on step 2000) LPIPS against FP at most W8A8_TOL above
                         that of step 2000: otherwise the recipe needs more than calibration on a DiT (reported, the
                         full recipe still runs if the test passed).

Usage (from the repository root, environment ~/venvs/repro_tinysr_train; on the cluster: cluster/binary/tinysr_check.sh):
  python binary/quick_tests/tinysr_check.py reproduce --out preset/train_output/binary_tinysr/check
  python binary/quick_tests/tinysr_check.py groups --out preset/train_output/binary_tinysr/check
  python binary/quick_tests/tinysr_check.py report --out <same> --run preset/train_output/binary/tinysr_keep2_2k \
      --lowbit preset/train_output/binary_lowbit/tinysr_keep2_2k
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))   # the repository root, for segesr and train
sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_check import load, psnr, set_binary
from segesr.binary import DEFAULT_WEIGHTS, binarizable, binarize_layers, build_model, position_group, selector

N_REPRO = 20
MIN_PSNR = 35.0
KEEP = 2
MAX_LPIPS_2K = 0.17
W8A8_TOL = 0.02
OFFICIAL = ROOT / "preset/datasets/output/tinysr/RealSR/sample00"
REALSR_LR = ROOT / "preset/datasets/test_datasets/RealSR/test_LR"

def blocks_of(unet):
    return sorted({position_group(n) for n, _ in binarizable(unet)}, key=lambda g: int(g[5:]))

@torch.no_grad()
def reproduce(args):
    from PIL import Image
    from torchvision.transforms import functional as TF

    from segesr.tinysr import TINYSR_DIR
    model = build_model("tinysr", DEFAULT_WEIGHTS["tinysr"], None, mixed_precision="fp16")
    sys.path.insert(0, str(TINYSR_DIR))
    from utils.wavelet_color_fix import adain_color_fix
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    values = {}
    for path in sorted(REALSR_LR.glob("*.png"))[:N_REPRO]:
        lr = Image.open(path).convert("RGB")
        x = TF.to_tensor(lr)[None].cuda()
        x = torch.nn.functional.interpolate(x, size=(x.shape[2] * 4, x.shape[3] * 4), mode="bicubic", align_corners=False)
        y = model(x.half() * 2 - 1).float().clamp(-1, 1)[0]
        sr = TF.to_pil_image((y * 0.5 + 0.5).clamp(0, 1).cpu())
        sr = adain_color_fix(target=sr, source=lr.resize(sr.size, Image.BICUBIC))
        sr.save(out / f"repro_{path.name}")
        values[path.name] = psnr(np.asarray(sr, np.float64), load(OFFICIAL / path.name))
        print(path.name, f"{values[path.name]:.2f} dB", flush=True)
    result = {"images": len(values), "psnr_vs_official": float(np.mean(list(values.values()))),
              "min_psnr_vs_official": float(min(values.values())), "per_image": values}
    (out / "reproduce.json").write_text(json.dumps(result, indent=1) + "\n")

@torch.no_grad()
def groups(args):
    import lpips

    import train

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = build_model("tinysr", DEFAULT_WEIGHTS["tinysr"], None)
    prompt = model.encode_prompt([""]).float()
    net_lpips = lpips.LPIPS(net="alex").cuda().eval()
    stems = train.stems(args.data_dir)
    val = train.PairedSet(args.data_dir, stems[-args.val_count:])
    params, names = binarize_layers(model.unet, lambda n: True)   # every layer: w0 kept for the teacher
    for p in params:
        p.requires_grad_(False)
    layers = {n: m for n, m in binarizable(model.unet) if n in names}
    blocks = blocks_of(model.unet)
    configs = {g: selector(binary=[g]) for g in [*blocks, "attn1", "ff"]}
    configs["ends"] = selector(keep_fp=[blocks[0], blocks[-1]])
    configs["all"] = selector()
    total = sum(m.weight.numel() for m in layers.values())
    results = {"base": "tinysr", "binarizable_params_m": total / 1e6, "layers": len(layers)}
    for config, select in configs.items():
        set_binary(layers, select)
        n = sum(m.weight.numel() for name, m in layers.items() if select(name))
        results[config] = {"binary_params_m": n / 1e6, **train.validate(model, None, prompt, net_lpips, val)}
        print(config, json.dumps(results[config]), flush=True)
    keep = sorted(blocks, key=lambda g: -results[g]["lpips_fp"])[:KEEP]
    results["keep"] = keep
    results["keep_share"] = sum(results[g]["binary_params_m"] for g in keep) / (total / 1e6)
    (out / "groups_tinysr.json").write_text(json.dumps(results, indent=1) + "\n")
    (out / "keep.txt").write_text(" ".join(keep) + "\n")
    print(f"kept blocks: {' '.join(keep)} ({100 * results['keep_share']:.1f}% of the binarizable weights)", flush=True)

def report(args):
    out = Path(args.out)
    rep = json.loads((out / "reproduce.json").read_text())
    g = json.loads((out / "groups_tinysr.json").read_text())
    blocks = sorted((k for k in g if k.startswith("block")), key=lambda k: int(k[5:]))
    print(f"{g['layers']} binarizable layers, {g['binarizable_params_m']:.0f}M weights")
    print(f"{'config':8s} {'LPIPS FP':>9s} {'PSNR FP':>8s} {'1-bit M':>8s}")
    for c in [*blocks, "attn1", "ff", "ends", "all"]:
        print(f"{c:8s} {g[c]['lpips_fp']:9.4f} {g[c]['psnr_fp']:8.2f} {g[c]['binary_params_m']:8.1f}")
    print(f"blocks by damage: {' '.join(sorted(blocks, key=lambda b: -g[b]['lpips_fp']))}; kept: {' '.join(g['keep'])} "
          f"({100 * g['keep_share']:.1f}%)")
    ok = rep["psnr_vs_official"] >= MIN_PSNR
    print(f"reproduction: adapter vs official {rep['psnr_vs_official']:.2f} dB (min {rep['min_psnr_vs_official']:.2f}, "
          f"rule >= {MIN_PSNR}) -> {'ok' if ok else 'FAIL'}")
    if args.run:
        history = {r["step"]: r for r in map(json.loads, (Path(args.run) / "val.jsonl").read_text().splitlines())}
        if 2000 in history:
            v = history[2000]["lpips_fp"]
            print(f"step 0 LPIPS vs FP {history[0]['lpips_fp']:.4f}, step 2000 {v:.4f} (rule <= {MAX_LPIPS_2K}) -> "
                  f"{'PASSED' if v <= MAX_LPIPS_2K and ok else 'FAILED'}")
            res = Path(args.lowbit or "") / "results.json"
            if args.lowbit and res.exists():
                w = json.loads(res.read_text())
                w = w.get("results", w).get("w8a8")
                if w:
                    print(f"W8A8: LPIPS vs FP {w['lpips_fp']:.4f} (+{w['lpips_fp'] - v:.4f}, tolerance {W8A8_TOL}) -> "
                          f"{'ok' if w['lpips_fp'] - v <= W8A8_TOL else 'needs more than calibration'}; "
                          f"{w['file_mb']:.0f} MB")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reproduce")
    g = sub.add_parser("groups")
    g.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    g.add_argument("--val_count", type=int, default=64)
    t = sub.add_parser("report")
    t.add_argument("--run", default=None)
    t.add_argument("--lowbit", default=None)
    for s in (r, g, t):
        s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"reproduce": reproduce, "groups": groups, "report": report}[args.cmd](args)

if __name__ == "__main__":
    main()
