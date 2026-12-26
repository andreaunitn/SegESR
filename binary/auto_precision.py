"""
Automatic mixed precision for the binary recipe (roadmap: binary-auto).

Which layers of the UNet keep more bits is chosen by the method instead of by hand (mix_hr keeps the position groups
down0, down1, up2, up3, picked from the group test of binary-sens). Plug-and-play for a one-step UNet: a probe of a few
minutes, then a plan under a memory budget, then the usual training (train.py --keep_layers <plan>) and the W8A8 of
binary/make_lowbit.py (which quantizes to 8 bits the layers a run kept in fp16, whatever they are).

probe   zero-shot damage of each binarizable layer alone at 1 bit (alpha * sign of the original weights, as at step 0
        of train.py): mean squared error of the output latents of the step (segesr.binary.denoised) against the
        full-precision model, on CALIB_COUNT training images (not the validation ones); the same for each position
        group, for the group-level control. One UNet forward per layer and image batch.
plan    the layers to keep under a budget of kept parameters: 0/1 knapsack that maximizes the damage avoided, with the
        probe damages taken as additive, exact by dynamic programming on the sizes rounded up to UNIT parameters.
        A plan file (keep: layer names) is read by train.py --keep_layers.

Cheap test, without training (subcommand run: probe, plans and check; report: the rules), on the validation images of
train.py (the last 64 LSDIR stems), as base_check groups: LPIPS and PSNR against the full-precision output at step 0,
for
  mix_hr        the hand-picked groups (the budget B0 of the test is their size);
  auto_<p>      the automatic plan at p% of B0 (p in FRACTIONS);
  groups_100    the knapsack over the 9 position groups at B0 (does the granularity matter?);
  random_100    random layers up to B0 (floor);
with the latent MSE on the probe images predicted by the sum of the probe damages and the measured one (additivity).
Run for FreqOrtho-SR and OSEDiff.

greedy  (second test, after the additive plan failed its rule on FreqOrtho) the plan measured as it goes: units of the
        UNet (a ResNet block, an attention block, a down/upsampler: unit_of), starting from the whole UNet at 1 bit; at
        each step every unit that still fits in B0 is put back in full precision on top of those already kept, the
        latent MSE on the probe images is measured, and the unit with the largest decrease per parameter is kept;
        until no unit fits (or none decreases the error). The plans at p% of B0 are the prefixes of this path. Checked
        as the first test (greedy_<p>, with mix_hr and groups_100 chosen exactly).
greedy --criterion lpips   (third test, after the greedy on the latent MSE failed: on FreqOrtho it reached a lower
        latent MSE than mix_hr with a much worse LPIPS, so the criterion does not follow the perceptual quality) the
        same greedy with, as the measure, the LPIPS of the decoded images against the decoded full-precision output on
        the probe images (the metric of the check, on other images). Outputs with the suffix _lpips.

Rules, fixed before the results (report), d = LPIPS against FP of auto_100 minus that of mix_hr, per base:
  passed       d <= -GAIN on at least one base and d <= TOL on the other: train the automatic plan at B0 (30 000 steps,
               as mix_hr) on the base with the larger gain;
  reproduces   |d| < GAIN on both bases: the method finds the hand-picked choice by itself (a plug-and-play method,
               no gain in quality); no training;
  failed       otherwise: the probe damages do not add up; next step a greedy plan that measures the damage as it goes.
  Also printed: the smallest p whose auto_<p> is within TOL of mix_hr (memory saving at the same step-0 quality) and the
  rank correlation between predicted and measured latent MSE.
  Result (26 Dec, job 1077396): failed (FreqOrtho d = +0.170, OSEDiff -0.009). The greedy test has the same rules with
  greedy_100 in place of auto_100 (passed: train greedy_100; reproduces: no training; failed: the direction stops at the
  group level, where the probe already ranks the groups of mix_hr first on both bases).
  Result (26 Dec, job 1077399): failed (greedy_100 0.397 / 0.416 against mix_hr 0.266 / 0.343); the exact group plan
  keeps the four groups of mix_hr on both bases. The LPIPS greedy has the same rules again (passed: train its plan at
  B0; reproduces or failed: the direction stops at the group level for good).
  Result (26 Dec, job 1077407): failed (greedy_100 0.392 / 0.420 against mix_hr 0.266 / 0.343). The greedy stops
  after 10-12 units on both bases: one unit back in full precision helps little while its neighbours stay at 1 bit.
  The direction stops at the group level.

Usage (from the repository root, one-step environment; on the cluster: cluster/binary/auto_precision.sh):
  python binary/auto_precision.py run --base freqortho --out preset/train_output/binary_auto
  python binary/auto_precision.py plan --base freqortho --fraction 0.75 --out preset/train_output/binary_auto
  python binary/auto_precision.py greedy --base freqortho --out preset/train_output/binary_auto
  python binary/auto_precision.py greedy --base freqortho --criterion lpips --out preset/train_output/binary_auto
  python binary/auto_precision.py report --out preset/train_output/binary_auto
Outputs in <out>/: probe_<base>.json, check_<base>.json, plan_<base>_auto_<p>.json; greedy_<base>.json (the path),
check_greedy_<base>.json, plan_<base>_greedy_<p>.json; with --criterion lpips greedy_lpips_<base>.json,
check_greedy_lpips_<base>.json, plan_<base>_greedy_lpips_<p>.json.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # the repository root, for segesr and train
from segesr.binary import (BASES, DEFAULT_WEIGHTS, POSITION, _conv2d_forward, _linear_forward, binarizable,
                           binarize_layers, build_model, clear_gate_records, denoised, position_group, selector)

MIX_HR_KEEP = ["down0", "down1", "up2", "up3"]
CALIB_COUNT = 16
CALIB_SEED = 0
UNIT = 50_000
FRACTIONS = (1.0, 0.75, 0.5, 0.25)
GAIN, TOL = 0.02, 0.005
BATCH = 4

# ---------------------------------------------------------------- plan

def knapsack(sizes, values, budget, unit=UNIT):
    """Indices of the items to keep: the largest sum of values with the sum of sizes (rounded up to unit) <= budget."""

    w = [max(1, -(-int(s) // unit)) for s in sizes]
    cap = int(budget // unit)
    best = np.zeros(cap + 1)
    take = np.zeros((len(w), cap + 1), bool)
    for i, (wi, vi) in enumerate(zip(w, values)):
        if wi > cap:
            continue
        cand = best[:cap + 1 - wi] + vi   # with item i, from the best of capacity c - wi without it
        better = cand > best[wi:]
        take[i, wi:] = better
        best[wi:] = np.where(better, cand, best[wi:])
    keep, c = [], cap
    for i in range(len(w) - 1, -1, -1):
        if take[i, c]:
            keep.append(i)
            c -= w[i]
    return sorted(keep)

def plan_layers(probe, budget):
    """Names of the layers to keep under `budget` kept parameters, from the probe results."""

    names = list(probe["layers"])
    sizes = [probe["layers"][n]["params"] for n in names]
    values = [max(probe["layers"][n]["mse"], 0.0) for n in names]
    return [names[i] for i in knapsack(sizes, values, budget)]

def plan_groups(probe, budget):
    """Position groups to keep under `budget`, from the group damages of the probe: exact over every subset (9 groups;
    the rounding of knapsack() made the four groups of mix_hr miss their own budget in the first test)."""

    groups = list(probe["groups"])
    best, best_value = [], -1.0
    for mask in range(1 << len(groups)):
        chosen = [g for i, g in enumerate(groups) if mask >> i & 1]
        if sum(probe["groups"][g]["params"] for g in chosen) <= budget:
            value = sum(max(probe["groups"][g]["mse"], 0.0) for g in chosen)
            if value > best_value:
                best, best_value = chosen, value
    return best

def unit_of(name):
    """The block a layer belongs to: down_blocks.<i>.<resnets|attentions|downsamplers>.<j>, mid_block.<kind>.<j>, ..."""

    parts = name.split(".")
    return ".".join(parts[:3] if parts[0] == "mid_block" else parts[:4])

def greedy_path(units, sizes, measure, budget, log=print):
    """Units kept one at a time: the one whose return to full precision lowers measure(kept) the most per parameter,
    among those that still fit in `budget`; stops when none fits or none lowers it. Returns the path
    [{unit, kept_params, mse}] (mse: the value of the measure, whatever it is), starting with the whole set at 1 bit
    (unit None)."""

    kept, used = [], 0
    current = measure(kept)
    path = [{"unit": None, "kept_params": 0, "mse": current}]
    while True:
        trials = {u: measure(kept + [u]) for u in units if u not in kept and used + sizes[u] <= budget}
        if not trials:
            break
        best = max(trials, key=lambda u: (current - trials[u]) / sizes[u])
        if trials[best] >= current:
            break
        kept.append(best)
        used += sizes[best]
        current = trials[best]
        path.append({"unit": best, "kept_params": used, "mse": current, "tried": len(trials)})
        log(f"greedy step {len(kept)}: {best} ({sizes[best] / 1e6:.1f}M, kept {used / 1e6:.1f}M), measure {current:.4e}")
    return path

def path_prefix(path, budget):
    """Units of the longest prefix of a greedy path within `budget`."""

    return [p["unit"] for p in path[1:] if p["kept_params"] <= budget]

def random_layers(probe, budget, seed=0):
    names = list(probe["layers"])
    random.Random(seed).shuffle(names)
    keep, used = [], 0
    for n in names:
        if used + probe["layers"][n]["params"] <= budget:
            keep.append(n)
            used += probe["layers"][n]["params"]
    return keep

def predicted_mse(probe, keep):
    keep = set(keep)
    return sum(r["mse"] for n, r in probe["layers"].items() if n not in keep)

def write_plan(path, base, keep, budget, probe, note):
    kept = sum(probe["layers"][n]["params"] for n in keep)
    path.write_text(json.dumps({"base": base, "budget_params": budget, "kept_params": kept,
                                "predicted_mse": predicted_mse(probe, keep), "note": note,
                                "keep": sorted(keep)}, indent=1) + "\n")

def load_plan(path):
    """The layer names of a plan file (train.py --keep_layers)."""

    return json.loads(Path(path).read_text())["keep"]

def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def budget_name(fraction):
    return f"auto_{round(fraction * 100)}"

# ---------------------------------------------------------------- model

def set_binary(layers, select):
    """The selected layers compute with alpha * sign (binarize_layers' forward), the others with their weights."""

    for name, m in layers.items():
        if select(name):
            m.forward = (_linear_forward if isinstance(m, torch.nn.Linear) else _conv2d_forward).__get__(m)
        else:
            m.__dict__.pop("forward", None)

class Bench:
    """The full-precision base model, every binarizable layer ready to switch to 1 bit, and the probe images."""

    @torch.no_grad()
    def __init__(self, args):
        import train

        self.train, self.args = train, args
        torch.manual_seed(0)
        self.model = model = build_model(args.base, DEFAULT_WEIGHTS[args.base], args.sd_path)
        self.prompt = model.encode_prompt([""]).float()
        model.text_encoder = None
        torch.cuda.empty_cache()
        model.unet.eval()
        params, names = binarize_layers(model.unet, lambda n: True)   # every layer: w0 kept for the teacher
        for p in params:
            p.requires_grad_(False)
        self.layers = {n: m for n, m in binarizable(model.unet) if n in names}
        stems = train.stems(args.data_dir)
        pool = stems[:-args.val_count]
        picked = torch.randperm(len(pool), generator=torch.Generator().manual_seed(CALIB_SEED))[:args.calib_count]
        calib = train.PairedSet(args.data_dir, [pool[i] for i in sorted(picked.tolist())])
        self.val = train.PairedSet(args.data_dir, stems[-args.val_count:])
        set_binary(self.layers, lambda n: False)
        self.batches = []   # (frequency features, latents, full-precision output latents)
        self.images = []    # full-precision output images, for image_lpips
        for i in range(0, len(calib), BATCH):
            lq = torch.stack([calib[j]["lq"] for j in range(i, min(i + BATCH, len(calib)))]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                features = model.extract_freq_features(lq)
                model.set_freq_features_for_lora(features)
                z = train.vae_latents(model.vae, lq)
                ref = denoised(model, z, train.unet_pred(model, z, self.prompt)).float()
                self.images.append(self.decode(ref))
            self.batches.append((features, z, ref))
        clear_gate_records(model.unet)

    def decode(self, x):
        vae = self.model.vae
        return vae.decode((x / vae.config.scaling_factor).to(vae.dtype)).sample.clamp(-1, 1).float()

    @torch.no_grad()
    def image_lpips(self, select):
        """LPIPS of the decoded output against the decoded full-precision output on the probe images, the selected
        layers at 1 bit (the metric of validate()'s lpips_fp)."""

        import lpips
        if not hasattr(self, "net_lpips"):
            self.net_lpips = lpips.LPIPS(net="alex").cuda().eval()
        set_binary(self.layers, select)
        total, k = 0.0, 0
        for (features, z, _), ref in zip(self.batches, self.images):
            self.model.set_freq_features_for_lora(features)
            with torch.autocast("cuda", dtype=torch.float16):
                x = self.decode(denoised(self.model, z, self.train.unet_pred(self.model, z, self.prompt)))
            total += self.net_lpips(x, ref).sum().item()
            k += len(z)
        clear_gate_records(self.model.unet)
        return total / k

    @torch.no_grad()
    def latent_mse(self, select):
        """MSE of the output latents against full precision on the probe images, the selected layers at 1 bit."""

        set_binary(self.layers, select)
        total, k = 0.0, 0
        for features, z, ref in self.batches:
            self.model.set_freq_features_for_lora(features)
            with torch.autocast("cuda", dtype=torch.float16):
                x = denoised(self.model, z, self.train.unet_pred(self.model, z, self.prompt)).float()
            total += ((x - ref) ** 2).mean().item() * len(z)
            k += len(z)
        clear_gate_records(self.model.unet)
        return total / k

    def probe(self):
        start = time.time()
        sizes = {n: m.weight.numel() for n, m in self.layers.items()}
        out = {"base": self.args.base, "calib_count": self.args.calib_count, "fp_mse": self.latent_mse(lambda n: False),
               "layers": {}, "groups": {}}
        for i, name in enumerate(self.layers):
            out["layers"][name] = {"params": sizes[name], "mse": self.latent_mse(lambda n, name=name: n == name)}
            if i % 25 == 0:
                print(f"probe {i + 1}/{len(self.layers)} {name}: {out['layers'][name]['mse']:.3e} "
                      f"({time.time() - start:.0f} s)", flush=True)
        for g in POSITION:
            out["groups"][g] = {"params": sum(s for n, s in sizes.items() if position_group(n) == g),
                                "mse": self.latent_mse(selector(binary=[g]))}
        out["mix_hr_params"] = sum(s for n, s in sizes.items() if position_group(n) in MIX_HR_KEEP)
        out["seconds"] = time.time() - start
        return out

    @torch.no_grad()
    def validate(self, keep):
        """train.validate with the layers not in `keep` at 1 bit."""

        import lpips
        if not hasattr(self, "net_lpips"):
            self.net_lpips = lpips.LPIPS(net="alex").cuda().eval()
        keep = set(keep)
        set_binary(self.layers, lambda n: n not in keep)
        return self.train.validate(self.model, None, self.prompt, self.net_lpips, self.val)

# ---------------------------------------------------------------- subcommands

def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Bench(args)
    probe_path = out / f"probe_{args.base}.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text())
        print(f"probe read from {probe_path}", flush=True)
    else:
        probe = bench.probe()
        probe_path.write_text(json.dumps(probe, indent=1) + "\n")
        print(f"probe: {len(probe['layers'])} layers in {probe['seconds']:.0f} s, fp {probe['fp_mse']:.2e}", flush=True)
    b0 = probe["mix_hr_params"]
    configs = {"mix_hr": [n for n in probe["layers"] if position_group(n) in MIX_HR_KEEP]}
    for f in FRACTIONS:
        configs[budget_name(f)] = plan_layers(probe, f * b0)
        write_plan(out / f"plan_{args.base}_{budget_name(f)}.json", args.base, configs[budget_name(f)], f * b0, probe,
                   f"automatic plan at {f:.0%} of the parameters mix_hr keeps")
    groups = plan_groups(probe, b0)
    configs["groups_100"] = [n for n in probe["layers"] if position_group(n) in groups]
    configs["random_100"] = random_layers(probe, b0)
    results = {"base": args.base, "b0_params": b0, "groups_100_kept": groups,
               "configs": check_configs(bench, probe, configs)}
    (out / f"check_{args.base}.json").write_text(json.dumps(results, indent=1) + "\n")

def check_configs(bench, probe, configs):
    out = {}
    for name, keep in configs.items():
        kept = sum(probe["layers"][n]["params"] for n in keep)
        r = {"kept_params_m": kept / 1e6, "kept_layers": len(keep), "predicted_mse": predicted_mse(probe, keep),
             "calib_mse": bench.latent_mse(lambda n, keep=set(keep): n not in keep), **bench.validate(keep)}
        out[name] = r
        print(name, json.dumps(r), flush=True)
    return out

def greedy(args):
    out = Path(args.out)
    probe = json.loads((out / f"probe_{args.base}.json").read_text())
    bench = Bench(args)
    b0 = probe["mix_hr_params"]
    units = {}
    for n in probe["layers"]:
        units.setdefault(unit_of(n), []).append(n)
    sizes = {u: sum(probe["layers"][n]["params"] for n in ns) for u, ns in units.items()}
    suffix = "" if args.criterion == "mse" else f"_{args.criterion}"
    path_file = out / f"greedy{suffix}_{args.base}.json"
    if path_file.exists():
        path = json.loads(path_file.read_text())["path"]
        print(f"greedy path read from {path_file}", flush=True)
    else:
        start = time.time()
        def measure(kept):
            keep = {n for u in kept for n in units[u]}
            return metric(lambda n: n not in keep)
        metric = bench.latent_mse if args.criterion == "mse" else bench.image_lpips
        path = greedy_path(list(units), sizes, measure, b0, log=lambda m: print(f"{m} ({time.time() - start:.0f} s)", flush=True))
        path_file.write_text(json.dumps({"base": args.base, "criterion": args.criterion, "b0_params": b0, "units": len(units),
                                         "seconds": time.time() - start, "path": path}, indent=1) + "\n")
    configs = {"mix_hr": [n for n in probe["layers"] if position_group(n) in MIX_HR_KEEP]}
    groups = plan_groups(probe, b0)
    configs["groups_100"] = [n for n in probe["layers"] if position_group(n) in groups]
    for f in FRACTIONS:
        name = f"greedy_{round(f * 100)}"
        configs[name] = [n for u in path_prefix(path, f * b0) for n in units[u]]
        write_plan(out / f"plan_{args.base}_greedy{suffix}_{round(f * 100)}.json", args.base, configs[name], f * b0, probe,
                   f"greedy plan (units measured in context, {args.criterion}) at {f:.0%} of the parameters mix_hr keeps")
    results = {"base": args.base, "b0_params": b0, "groups_100_kept": groups, "configs": check_configs(bench, probe, configs)}
    (out / f"check_greedy{suffix}_{args.base}.json").write_text(json.dumps(results, indent=1) + "\n")

def plan(args):
    out = Path(args.out)
    probe = json.loads((out / f"probe_{args.base}.json").read_text())
    budget = args.budget_m * 1e6 if args.budget_m else args.fraction * probe["mix_hr_params"]
    keep = plan_layers(probe, budget)
    path = Path(args.plan) if args.plan else out / f"plan_{args.base}_{budget_name(budget / probe['mix_hr_params'])}.json"
    write_plan(path, args.base, keep, budget, probe, f"automatic plan, budget {budget / 1e6:.1f}M parameters")
    print(f"{path}: {len(keep)} layers kept, {sum(probe['layers'][n]['params'] for n in keep) / 1e6:.1f}M parameters")

def report(args):
    out = Path(args.out)
    for kind, prefix, rule_config in (("additive plan", "check_", "auto"), ("greedy plan", "check_greedy_", "greedy"),
                                      ("greedy plan, LPIPS criterion", "check_greedy_lpips_", "greedy")):
        checks = {b: json.loads((out / f"{prefix}{b}.json").read_text()) for b in BASES if (out / f"{prefix}{b}.json").exists()}
        if checks:
            print(f"######## {kind}")
            report_checks(checks, rule_config)

def report_checks(checks, rule_config):
    deltas = {}
    for base, c in checks.items():
        r = c["configs"]
        print(f"== {base}: B0 = {c['b0_params'] / 1e6:.1f}M parameters (mix_hr); groups_100 keeps {' '.join(c['groups_100_kept'])}")
        print(f"{'config':12s} {'kept M':>7s} {'layers':>6s} {'LPIPS_fp':>9s} {'PSNR_fp':>8s} {'pred MSE':>9s} {'MSE':>9s}")
        for name, x in r.items():
            print(f"{name:12s} {x['kept_params_m']:7.1f} {x['kept_layers']:6d} {x['lpips_fp']:9.4f} {x['psnr_fp']:8.2f} "
                  f"{x['predicted_mse']:9.2e} {x['calib_mse']:9.2e}")
        names = list(r)
        print(f"additivity: rank correlation predicted / measured latent MSE {spearman([r[n]['predicted_mse'] for n in names], [r[n]['calib_mse'] for n in names]):.2f}")
        ref = r["mix_hr"]["lpips_fp"]
        ok = [f for f in FRACTIONS if r[f"{rule_config}_{round(f * 100)}"]["lpips_fp"] <= ref + TOL]
        print(f"memory: smallest budget within {TOL} of mix_hr: {f'{min(ok):.0%} of B0' if ok else 'none'}")
        deltas[base] = r[f"{rule_config}_100"]["lpips_fp"] - ref
        print(f"d = {rule_config}_100 - mix_hr = {deltas[base]:+.4f}")
    if len(deltas) < 2:
        print("rule: needs both bases")
        return
    d = list(deltas.values())
    if min(d) <= -GAIN and max(d) <= TOL:
        best = min(deltas, key=deltas.get)
        print(f"rule: PASSED (train the {rule_config} plan at B0 on {best})")
    elif max(abs(x) for x in d) < GAIN:
        print("rule: REPRODUCES (the method finds the hand-picked choice; no training)")
    else:
        print("rule: FAILED (next step: see the rules in the docstring)")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    pl = sub.add_parser("plan")
    pl.add_argument("--base", choices=BASES, required=True)
    pl.add_argument("--fraction", type=float, default=1.0, help="Budget as a fraction of the parameters mix_hr keeps.")
    pl.add_argument("--budget_m", type=float, default=None, help="Budget in millions of kept parameters (overrides --fraction).")
    pl.add_argument("--plan", default=None, help="Plan file to write (default: <out>/plan_<base>_auto_<p>.json).")
    gr = sub.add_parser("greedy")
    gr.add_argument("--criterion", choices=("mse", "lpips"), default="mse",
                    help="Measure of the greedy on the probe images: latent MSE or LPIPS of the decoded images.")
    rep = sub.add_parser("report")
    for s in (r, gr):
        s.add_argument("--base", choices=BASES, required=True)
        s.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
        s.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
        s.add_argument("--val_count", type=int, default=64)
        s.add_argument("--calib_count", type=int, default=CALIB_COUNT)
    for s in (r, pl, gr, rep):
        s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"run": run, "plan": plan, "greedy": greedy, "report": report}[args.cmd](args)

if __name__ == "__main__":
    main()
