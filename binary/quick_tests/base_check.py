"""
Cheap test of a new base model for the binary recipe, without training (roadmap: binary-osediff).

groups   The full-precision base model against itself with the layers of one group binarized at a time (alpha * sign of
         the original weights, as at step 0 of train.py), on the validation images of train.py (the last 64 LSDIR stems):
         LPIPS and PSNR against the full-precision output (and against the GT). Configurations: the 9 position groups,
         mix_hr (everything at 1 bit but down0, down1, up2, up3, as the run mix_hr at its step 0) and all. Run for
         FreqOrtho-SR and for OSEDiff, so that the groups compare; FreqOrtho-SR mix_hr must reproduce the step 0 of the
         run mix_hr (LPIPS against FP 0.266). For OSEDiff also the empty-prompt embedding against the one PassionSR
         stores.
compare  The full-precision OSEDiff of test.py (--checkpoint none --base osediff, latents sampled as in the official
         code) against the outputs of passionsr_fp (the same model through the PassionSR code): PSNR per image, with two
         runs of ours on the same images as the floor set by the sampling.
report   The rules, fixed before the results:
         reproduction  FreqOrtho-SR mix_hr within REPRODUCE_TOL of 0.266, and ours against passionsr_fp at least
                       MIN_PSNR dB or within FLOOR_MARGIN dB of the floor;
         transfer      OSEDiff mix_hr at most MAX_MIX_HR (otherwise the blocks kept in fp16 do not transfer: automatic
                       precision first, roadmap binary-auto). Also printed: the groups ranked by damage on both models.

Usage (from the repository root, one-step environment; on the cluster: cluster/binary/base_check.sh):
  python binary/quick_tests/base_check.py groups --base osediff --out preset/train_output/binary_osediff/check
  python binary/quick_tests/base_check.py compare --ours <dir> --again <dir> --ref <dir> --out <same>
  python binary/quick_tests/base_check.py report --out <same>
"""

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))   # the repository root, for segesr and train
from segesr.binary import (DEFAULT_WEIGHTS, POSITION, _conv2d_forward, _linear_forward, binarizable, binarize_layers,
                           build_model, selector)

MIX_HR_KEEP = ["down0", "down1", "up2", "up3"]
MIX_HR_STEP0 = 0.2656   # val.jsonl of preset/train_output/binary/mix_hr, step 0
REPRODUCE_TOL = 0.005
MIN_PSNR = 40.0
FLOOR_MARGIN = 1.0
MAX_MIX_HR = 0.35
PASSIONSR_PROMPT = ROOT / "preset/external/PassionSR/preset/models/empty_context_embedding.pt"

def configurations():
    out = {g: selector(binary=[g]) for g in POSITION}
    out["mix_hr"] = selector(keep_fp=MIX_HR_KEEP)
    out["all"] = selector()
    return out

def set_binary(layers, select):
    """The selected layers compute with alpha * sign (binarize_layers' forward), the others with their weights."""

    for name, m in layers.items():
        if select(name):
            m.forward = types.MethodType(_linear_forward if isinstance(m, torch.nn.Linear) else _conv2d_forward, m)
        else:
            m.__dict__.pop("forward", None)

@torch.no_grad()
def groups(args):
    import lpips

    import train

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = build_model(args.base, DEFAULT_WEIGHTS[args.base], args.sd_path)
    prompt = model.encode_prompt([""]).float()
    extra = {}
    if args.base == "osediff" and PASSIONSR_PROMPT.exists():
        stored = torch.load(PASSIONSR_PROMPT, map_location="cpu").float().reshape(prompt.shape)
        extra["prompt_max_abs_diff_vs_passionsr"] = (stored - prompt.cpu()).abs().max().item()
    model.text_encoder = None
    torch.cuda.empty_cache()
    net_lpips = lpips.LPIPS(net="alex").cuda().eval()
    stems = train.stems(args.data_dir)
    val = train.PairedSet(args.data_dir, stems[-args.val_count:])
    params, names = binarize_layers(model.unet, lambda n: True)   # every layer: w0 kept for the teacher
    for p in params:
        p.requires_grad_(False)
    layers = {n: m for n, m in binarizable(model.unet) if n in names}
    results = {"base": args.base, **extra}
    print(json.dumps(extra), flush=True)
    for config, select in configurations().items():
        set_binary(layers, select)
        n = sum(m.weight.numel() for name, m in layers.items() if select(name))
        results[config] = {"binary_params_m": n / 1e6, **train.validate(model, None, prompt, net_lpips, val)}
        print(config, json.dumps(results[config]), flush=True)
    (out / f"groups_{args.base}.json").write_text(json.dumps(results, indent=1) + "\n")

def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), np.float64)

def psnr(a, b):
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    mse = ((a[:h, :w] - b[:h, :w]) ** 2).mean()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10))

def compare(args):
    ours, again, ref = Path(args.ours), Path(args.again), Path(args.ref)
    names = sorted(p.name for p in ours.glob("*.png"))
    if not names:
        raise SystemExit(f"no outputs in {ours}")
    vs_ref = [psnr(load(ours / n), load(ref / n)) for n in names]
    floor = [psnr(load(ours / n), load(again / n)) for n in names if (again / n).exists()]
    result = {"images": len(names), "psnr_vs_passionsr_fp": float(np.mean(vs_ref)), "min_vs_passionsr_fp": float(np.min(vs_ref)),
              "floor_images": len(floor), "psnr_floor": float(np.mean(floor)) if floor else None}
    print(json.dumps(result), flush=True)
    (Path(args.out) / "compare.json").write_text(json.dumps(result, indent=1) + "\n")

def report(args):
    out = Path(args.out)
    fo, os_ = (json.loads((out / f"groups_{b}.json").read_text()) for b in ("freqortho", "osediff"))
    cmp = json.loads((out / "compare.json").read_text())
    print(f"{'config':8s} {'FreqOrtho':>10s} {'OSEDiff':>10s}   LPIPS against FP (PSNR against FP)")
    for c in [*POSITION, "mix_hr", "all"]:
        print(f"{c:8s} {fo[c]['lpips_fp']:10.4f} {os_[c]['lpips_fp']:10.4f}   ({fo[c]['psnr_fp']:.2f} / {os_[c]['psnr_fp']:.2f})")
    for name, r in (("FreqOrtho", fo), ("OSEDiff", os_)):
        print(f"{name} groups by damage: {' '.join(sorted(POSITION, key=lambda g: -r[g]['lpips_fp']))}")
    if "prompt_max_abs_diff_vs_passionsr" in os_:
        print(f"empty prompt, max |ours - PassionSR|: {os_['prompt_max_abs_diff_vs_passionsr']:.2e}")
    floor = cmp["psnr_floor"]
    ok_fp = cmp["psnr_vs_passionsr_fp"] >= MIN_PSNR or (floor is not None and cmp["psnr_vs_passionsr_fp"] >= floor - FLOOR_MARGIN)
    ok_fo = abs(fo["mix_hr"]["lpips_fp"] - MIX_HR_STEP0) <= REPRODUCE_TOL
    print(f"reproduction: FreqOrtho mix_hr {fo['mix_hr']['lpips_fp']:.4f} vs {MIX_HR_STEP0} -> {'ok' if ok_fo else 'FAIL'}; "
          f"OSEDiff vs passionsr_fp {cmp['psnr_vs_passionsr_fp']:.2f} dB (floor {floor}) -> {'ok' if ok_fp else 'FAIL'}")
    passed = os_["mix_hr"]["lpips_fp"] <= MAX_MIX_HR
    print(f"transfer: OSEDiff mix_hr {os_['mix_hr']['lpips_fp']:.4f} (max {MAX_MIX_HR}) -> {'PASSED' if passed else 'FAILED'}")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("groups")
    g.add_argument("--base", choices=["freqortho", "osediff"], required=True)
    g.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    g.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    g.add_argument("--val_count", type=int, default=64)
    c = sub.add_parser("compare")
    c.add_argument("--ours", required=True)
    c.add_argument("--again", required=True)
    c.add_argument("--ref", required=True)
    r = sub.add_parser("report")
    for s in (g, c, r):
        s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"groups": groups, "compare": compare, "report": report}[args.cmd](args)

if __name__ == "__main__":
    main()
