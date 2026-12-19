"""
Quantized activations on top of the 1-bit weights, cheap test without training (roadmap: binary).

Question: how much quality does a trained binary FreqOrtho-SR (weights at 1 bit, activations in fp16) lose when the
inputs of its layers are quantized to 8 or 4 bits, and where? The quantization is simulated: the input of each chosen
Linear / Conv2d is rounded to a uniform grid with zero point, whose range is fixed beforehand on a few training images
(the range with the smallest squared error on them). One-step model: one timestep, so one range per layer.

Not quantized: the inputs of conv_in, conv_out and the time embedding, the LoRAs (they read the original input), and the
products between activations in the attention (softmax and Q K^T).

Configurations, <scope>-a<bits>-<range>:
  scope  bin: only the layers with 1-bit weights; all: also the groups kept in fp16 (mix_hr: the high resolutions)
  range  t: one per layer (what an integer kernel wants); c: one per input channel (not usable as such, it shows how
         much of the loss comes from a few channels with large values)
and <group>-a4-t: only the layers of that group, to see where the 4-bit loss is.

Measured on the validation images of train.py (last 64 of LSDIR, never trained on, not used for the ranges): the same
metrics as val.jsonl. The model without activation quantization must reproduce the last line of the run's val.jsonl.

Rules, fixed before the results (LPIPS against the full-precision output, bin scope, range t):
  8 bits: passed if it grows by at most A8_MAX_RISE;
  4 bits: worth training if it is at most the value the same run had at step 0, with 1-bit weights and no training
          (a loss of that size is one the training has already recovered once).

Usage (from the repository root; on the cluster: cluster/binary_act_quant.sh):
  python binary_act_quant.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_act/mix_hr
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from segesr.binary import GROUPS, binarizable, position_group, type_group

A8_MAX_RISE = 0.02
REPRODUCE_TOL = 0.005

# ---------------------------------------------------------------- quantizer

def fake_quant(x, lo, hi, bits):
    """x on the uniform grid of 2^bits values between lo <= 0 and hi >= 0 (zero is on the grid), clipped to it."""

    n = 2 ** bits - 1
    scale = ((hi - lo) / n).clamp_min(1e-8)
    zero = torch.round(-lo / scale)
    return ((torch.round(x / scale) + zero).clamp(0, n) - zero) * scale

def best_range(sample, lo, hi, bits, per_channel, steps=20):
    """The fractions of (lo, hi) with the smallest squared error on the sample (positions x channels)."""

    fractions = torch.logspace(0, -2, steps, device=sample.device)
    if not per_channel:
        lo, hi = lo.min(), hi.max()
    best_lo, best_hi, best = lo.clone(), hi.clone(), torch.full_like(hi, float("inf"))
    for f_lo in fractions if bool((lo < 0).any()) else fractions[:1]:
        for f_hi in fractions if bool((hi > 0).any()) else fractions[:1]:
            err = (fake_quant(sample, lo * f_lo, hi * f_hi, bits) - sample).square()
            err = err.mean(0) if per_channel else err.mean()
            better = err < best
            best = torch.where(better, err, best)
            best_lo = torch.where(better, lo * f_lo, best_lo)
            best_hi = torch.where(better, hi * f_hi, best_hi)
    return best_lo, best_hi, best

def by_channel(x, conv):
    return (x.movedim(1, -1) if conv else x).reshape(-1, x.shape[1] if conv else x.shape[-1])

class Observer:
    """Range and a sample of the inputs of one layer: `positions` random positions per call, all channels."""

    def __init__(self, conv, positions):
        self.conv, self.positions, self.rows, self.lo, self.hi = conv, positions, [], None, None

    def __call__(self, module, inputs):
        x = by_channel(inputs[0].detach().float(), self.conv)
        lo, hi = x.amin(0).clamp_max(0), x.amax(0).clamp_min(0)   # zero always in the range
        self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
        self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)
        keep = x if len(x) <= self.positions else x[torch.randint(len(x), (self.positions,), device=x.device)]
        self.rows.append(keep.cpu())

class Quantizer:
    """Forward pre-hook: quantizes the input of the layer."""

    def __init__(self, conv, lo, hi, bits):
        shape = (1, -1, 1, 1) if conv and lo.dim() else (-1,) if lo.dim() else ()
        self.lo, self.hi, self.bits = lo.reshape(shape), hi.reshape(shape), bits

    def __call__(self, module, inputs):
        x = inputs[0]
        return (fake_quant(x.float(), self.lo, self.hi, self.bits).to(x.dtype), *inputs[1:])

def is_conv(module):
    return isinstance(module, torch.nn.Conv2d)

# ---------------------------------------------------------------- configurations

def configurations():
    """name -> (scope or group, bits, per channel)"""

    out = {f"{scope}-a{bits}-{r}": (scope, bits, r == "c")
           for scope in ("bin", "all") for bits in (8, 4) for r in ("t", "c")}
    out.update({f"{g}-a4-t": (g, 4, False) for g in GROUPS})
    return out

def chosen_layers(scope, layers, binary):
    if scope == "all":
        return list(layers)
    if scope == "bin":
        return [n for n in layers if n in binary]
    return [n for n in layers if scope in (position_group(n), type_group(n))]

def verdict(results, base, zero_shot):
    """The two rules of the docstring. base: the model without activation quantization."""

    a8, a4 = results["bin-a8-t"]["lpips_fp"], results["bin-a4-t"]["lpips_fp"]
    return {"a8_rise": a8 - base["lpips_fp"], "a8_pass": a8 - base["lpips_fp"] <= A8_MAX_RISE,
            "a4": a4, "a4_limit": zero_shot["lpips_fp"], "a4_worth_training": a4 <= zero_shot["lpips_fp"]}

# ---------------------------------------------------------------- test

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="Finished run of train.py (--mode weights).")
    p.add_argument("--step", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--calib_count", type=int, default=32, help="Training images that fix the ranges.")
    p.add_argument("--positions", type=int, default=64, help="Positions kept per layer and image.")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args(argv)

@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    import lpips

    import train
    from segesr.binary import build_freqortho, clear_gate_records, load_packed

    start, run, out = time.time(), Path(args.run), Path(args.out)
    cfg = json.loads((run / "config.json").read_text())
    history = {r["step"]: r for r in map(json.loads, (run / "val.jsonl").read_text().splitlines())}
    if cfg["mode"] != "weights" or args.step not in history or 0 not in history:
        raise SystemExit(f"{run}: needs a --mode weights run with the validations at steps 0 and {args.step}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    model = build_freqortho(cfg["init_weights"], cfg["sd_path"])
    prompt = model.encode_prompt([""]).float()
    net_lpips = lpips.LPIPS(net="alex").cuda().eval()
    stems = train.stems(cfg["data_dir"])
    val = train.PairedSet(cfg["data_dir"], stems[-cfg["val_count"]:])
    pool = stems[:-cfg["val_count"]]
    picked = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))[:args.calib_count]
    calib = train.PairedSet(cfg["data_dir"], [pool[i] for i in picked.tolist()])

    def batches(dataset, size=4):
        for i in range(0, len(dataset), size):
            items = [dataset[j] for j in range(i, min(i + size, len(dataset)))]
            yield torch.stack([e["lq"] for e in items]).cuda(), torch.stack([e["gt"] for e in items]).cuda()

    def outputs(lq):
        with torch.autocast("cuda", dtype=torch.float16):
            z = train.encode(model, lq)
            return train.decode(model, z, train.unet_pred(model, z, prompt)).float()

    val_batches = [(lq.cpu(), gt.cpu()) for lq, gt in batches(val)]
    reference = [outputs(lq.cuda()).cpu() for lq, _ in val_batches]   # full-precision FreqOrtho-SR

    checkpoint = torch.load(run / "checkpoints" / f"binary_{args.step}.pt", map_location="cpu", weights_only=True)
    print(f"{load_packed(model.unet, checkpoint)} layers with 1-bit weights", flush=True)
    layers = dict(binarizable(model.unet))
    binary = set(checkpoint["layers"])

    def evaluate():
        sums = dict.fromkeys(("mse", "lpips", "mse_fp", "lpips_fp"), 0.0)
        for (lq, gt), ref in zip(val_batches, reference):
            x, gt, ref = outputs(lq.cuda()), gt.cuda(), ref.cuda()
            sums["mse"] += F.mse_loss(x, gt).item() * len(x)
            sums["lpips"] += net_lpips(x, gt).sum().item()
            sums["mse_fp"] += F.mse_loss(x, ref).item() * len(x)
            sums["lpips_fp"] += net_lpips(x, ref).sum().item()
        clear_gate_records(model.unet)
        k = len(val)
        return {"psnr": train.psnr(sums["mse"] / k), "lpips": sums["lpips"] / k,
                "psnr_fp": train.psnr(sums["mse_fp"] / k), "lpips_fp": sums["lpips_fp"] / k}

    base = evaluate()
    print("no activation quantization", json.dumps(base), flush=True)
    if abs(base["lpips_fp"] - history[args.step]["lpips_fp"]) > REPRODUCE_TOL:
        raise SystemExit(f"does not reproduce the run's validation: {history[args.step]}")

    observers = {n: Observer(is_conv(m), args.positions) for n, m in layers.items()}
    handles = [m.register_forward_pre_hook(observers[n]) for n, m in layers.items()]
    for lq, _ in batches(calib, size=1):
        outputs(lq)
    for h in handles:
        h.remove()
    clear_gate_records(model.unet)
    unseen = [n for n, o in observers.items() if not o.rows]
    if unseen:
        raise SystemExit(f"{len(unseen)} layers never called, e.g. {unseen[:3]}")

    ranges, report = {}, {}
    for name, o in observers.items():
        sample = torch.cat(o.rows).cuda()
        power = sample.square().mean().clamp_min(1e-12)
        report[name] = {"max_over_rms": (torch.maximum(o.hi.max(), -o.lo.min()) / power.sqrt()).item()}
        for bits in (8, 4):
            for per_channel in (False, True):
                lo, hi, err = best_range(sample, o.lo, o.hi, bits, per_channel)
                ranges[name, bits, per_channel] = lo, hi
                report[name][f"noise_a{bits}_{'c' if per_channel else 't'}"] = (err.mean() / power).item()
        o.rows.clear()
    print(f"ranges of {len(layers)} layers fixed on {len(calib)} images, {time.time() - start:.0f} s", flush=True)

    results = {}
    for name, (scope, bits, per_channel) in configurations().items():
        chosen = chosen_layers(scope, layers, binary)
        handles = [layers[n].register_forward_pre_hook(
            Quantizer(is_conv(layers[n]), *ranges[n, bits, per_channel], bits)) for n in chosen]
        results[name] = {"layers": len(chosen), **evaluate()}
        for h in handles:
            h.remove()
        print(name, json.dumps(results[name]), flush=True)

    rules = verdict(results, base, history[0])
    (out / "results.json").write_text(json.dumps(
        {"run": str(run), "step": args.step, "args": vars(args), "base": base, "results": results, "rules": rules,
         "layers": report}, indent=1) + "\n")
    print(json.dumps(rules), flush=True)
    print(f"Saved to {out / 'results.json'}, {time.time() - start:.0f} s", flush=True)

if __name__ == "__main__":
    main()
