"""
Calibration and simulated quantization for the tests without training of the binary UNet, and for the low-bit
checkpoints (roadmap: binary). Used by binary/quick_tests/*.py and binary/make_lowbit.py; the checkpoint format and the
training form are in segesr/lowbit.py.

Bench          a finished run of train.py on its validation images, against the full-precision base model
               (FreqOrtho-SR or OSEDiff), and the inputs of its layers observed on a few training images (Observer)
best_range     the clipping range of uniform quantization with the smallest squared error on a sample of inputs
Quantizer      forward pre-hook quantizing the input of a layer (one range per layer or per channel)
InputRanges, choose, ScaledQuantizer
               per-channel scaling of the inputs folded into the weights (as in SmoothQuant), its strength chosen per
               layer by the expected error of the output
plan, RotQuantizer, RangeObserver, full_range
               the same with an orthogonal rotation of the input channels after the scaling (roadmap: binary-rot-a4)
unet_megabytes size of the UNet as stored

Quantization is simulated in floating point. Not quantized anywhere: conv_in, conv_out, the time embedding, the LoRAs
(they read the original input), biases and the products between activations in the attention.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from segesr.binary import binarizable, clear_gate_records
from segesr.lowbit import along_inputs, fake_quant, quant_weight, rotate

REPRODUCE_TOL = 0.005   # the run's validation must be reproduced by Bench within this LPIPS

# ---------------------------------------------------------------- quantizer, observation, bench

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

def parse_args(argv, doc):
    p = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    p.add_argument("--run", required=True, help="Finished run of train.py (--mode weights).")
    p.add_argument("--step", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--calib_count", type=int, default=32, help="Training images that fix the ranges.")
    p.add_argument("--positions", type=int, default=64, help="Positions kept per layer and image.")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args(argv)

class Bench:
    """A trained run of train.py on its validation images, against the full-precision base model, and the observed inputs
    of its layers. Refuses to start if it does not reproduce the validation of the run."""

    @torch.no_grad()
    def __init__(self, args):
        import lpips

        import train
        from segesr.binary import build_model, load_packed

        self.start, self.args, self.train, run = time.time(), args, train, Path(args.run)
        cfg = json.loads((run / "config.json").read_text())
        history = {r["step"]: r for r in map(json.loads, (run / "val.jsonl").read_text().splitlines())}
        if cfg["mode"] != "weights" or args.step not in history or 0 not in history:
            raise SystemExit(f"{run}: needs a --mode weights run with the validations at steps 0 and {args.step}")
        self.zero_shot = history[0]
        torch.manual_seed(args.seed)

        self.model = build_model(cfg.get("base", "freqortho"), cfg["init_weights"], cfg["sd_path"])
        self.prompt = self.model.encode_prompt([""]).float()
        self.net_lpips = lpips.LPIPS(net="alex").cuda().eval()
        stems = train.stems(cfg["data_dir"])
        lq_dir = "lr" if cfg.get("base") == "adcsr" else "sr_bicubic"   # AdcSR takes the LR itself, as in train.py
        val = train.PairedSet(cfg["data_dir"], stems[-cfg["val_count"]:], lq_dir=lq_dir)
        pool = stems[:-cfg["val_count"]]
        picked = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))[:args.calib_count]
        self.calib = train.PairedSet(cfg["data_dir"], [pool[i] for i in picked.tolist()], lq_dir=lq_dir)
        self.val = [(lq.cpu(), gt.cpu()) for lq, gt in self.batches(val)]
        self.reference = [self.outputs(lq.cuda()).cpu() for lq, _ in self.val]   # the full-precision base model

        checkpoint = torch.load(run / "checkpoints" / f"binary_{args.step}.pt", map_location="cpu", weights_only=True)
        print(f"{load_packed(self.model.unet, checkpoint)} layers with 1-bit weights", flush=True)
        self.layers = dict(binarizable(self.model.unet))
        self.binary = set(checkpoint["layers"])
        self.base = self.evaluate()
        print("no activation quantization", json.dumps(self.base), flush=True)
        if abs(self.base["lpips_fp"] - history[args.step]["lpips_fp"]) > REPRODUCE_TOL:
            raise SystemExit(f"does not reproduce the run's validation: {history[args.step]}")

    @staticmethod
    def batches(dataset, size=4):
        for i in range(0, len(dataset), size):
            items = [dataset[j] for j in range(i, min(i + size, len(dataset)))]
            yield torch.stack([e["lq"] for e in items]).cuda(), torch.stack([e["gt"] for e in items]).cuda()

    def outputs(self, lq):
        with torch.autocast("cuda", dtype=torch.float16):
            z = self.train.encode(self.model, lq)
            return self.train.decode(self.model, z, self.train.unet_pred(self.model, z, self.prompt)).float()

    @torch.no_grad()
    def evaluate(self):
        sums, k = dict.fromkeys(("mse", "lpips", "mse_fp", "lpips_fp"), 0.0), 0
        for (lq, gt), ref in zip(self.val, self.reference):
            x, gt, ref = self.outputs(lq.cuda()), gt.cuda(), ref.cuda()
            sums["mse"] += F.mse_loss(x, gt).item() * len(x)
            sums["lpips"] += self.net_lpips(x, gt).sum().item()
            sums["mse_fp"] += F.mse_loss(x, ref).item() * len(x)
            sums["lpips_fp"] += self.net_lpips(x, ref).sum().item()
            k += len(x)
        clear_gate_records(self.model.unet)
        return {"psnr": self.train.psnr(sums["mse"] / k), "lpips": sums["lpips"] / k,
                "psnr_fp": self.train.psnr(sums["mse_fp"] / k), "lpips_fp": sums["lpips_fp"] / k}

    @torch.no_grad()
    def observe(self):
        """layer name -> Observer, on the calibration images"""
        observers = {n: Observer(is_conv(m), self.args.positions) for n, m in self.layers.items()}
        handles = [m.register_forward_pre_hook(observers[n]) for n, m in self.layers.items()]
        for lq, _ in self.batches(self.calib, size=1):
            self.outputs(lq)
        for h in handles:
            h.remove()
        clear_gate_records(self.model.unet)
        unseen = [n for n, o in observers.items() if not o.rows]
        if unseen:
            raise SystemExit(f"{len(unseen)} layers never called, e.g. {unseen[:3]}")
        return observers

    def save(self, out, **content):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(
            {"run": self.args.run, "step": self.args.step, "args": vars(self.args), "base": self.base, **content},
            indent=1) + "\n")
        print(f"Saved to {out / 'results.json'}, {time.time() - self.start:.0f} s", flush=True)

# ---------------------------------------------------------------- per-channel scaling

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)

FP = 16

def channel_scale(span, strength):
    """One factor per input channel; dead channels follow the smallest allowed span."""

    return span.clamp_min(max(span.max().item(), 1e-12) * 1e-4) ** strength

class ScaledQuantizer:
    """Forward pre-hook: x / s quantized with one range, then times s (the s that an integer kernel has in its weights)."""

    def __init__(self, conv, scale, lo, hi, bits):
        self.scale, self.inner = scale.reshape((1, -1, 1, 1) if conv else (-1,)), Quantizer(conv, lo, hi, bits)

    def __call__(self, module, inputs):
        x, *rest = inputs
        return ((self.inner(module, (x.float() / self.scale,))[0] * self.scale).to(x.dtype), *rest)

class InputRanges:
    """Calibration of the inputs of one layer at a number of bits: for each strength, the range and the error left in
    each channel."""

    def __init__(self, sample, lo, hi, bits, strengths=STRENGTHS):
        self.bits, self.power, self.options = bits, sample.square().mean(0), {}
        span = torch.maximum(hi, -lo)
        for strength in strengths:
            s = channel_scale(span, strength)
            if bits == FP:
                self.options[strength] = s, None, None, torch.zeros_like(s)
                continue
            lo_s, hi_s, _ = best_range(sample / s, lo / s, hi / s, bits, per_channel=False)
            err = (fake_quant(sample / s, lo_s, hi_s, bits) - sample / s).square().mean(0) * s.square()
            self.options[strength] = s, lo_s, hi_s, err

def choose(w, ranges, w_bits, strengths=STRENGTHS):
    """(expected relative error of the output, strength, quantized weight). Errors of different input channels, and
    those of weights and inputs, are taken as independent: the noise of the inputs times the weights, plus the inputs
    times the noise of the weights."""

    def energy(v):
        return v.transpose(0, 1).flatten(1).square().sum(1)   # per input channel

    total, best = (ranges.power * energy(w)).sum().clamp_min(1e-12), None
    for strength in strengths:
        s, _, _, err = ranges.options[strength]
        s = along_inputs(s, w)
        wq = w if w_bits == FP else quant_weight(w * s, w_bits) / s
        noise = ((err * energy(wq)).sum() + (ranges.power * energy(wq - w)).sum()) / total
        if best is None or noise < best[0]:
            best = noise.item(), strength, wq
    return best

def unet_megabytes(unet, layers, binary, chosen, w_bits, act_bits):
    """Weights of the UNet as stored: 1 bit or w_bits for the quantized ones, with the fp16 scales of their output (and,
    when the inputs are quantized, input) channels; the rest in fp16."""

    size = 2 * sum(p.numel() for p in unet.parameters())
    for n, m in layers.items():
        bits = 1 if n in binary else w_bits if n in chosen else FP
        if bits < FP:
            size += m.weight.numel() * (bits / 8 - 2) + 2 * m.weight.shape[0]
            size += 2 * m.weight.shape[1] if n in chosen and act_bits < FP else 0
    return size / 1e6

# ---------------------------------------------------------------- rotation

VAE_SKIP = ("encoder.conv_in", "decoder.conv_out", "quant_conv", "post_quant_conv")

class RotQuantizer:
    """Forward pre-hook: x -> s * Q((x / s) R) R^T, what the layer sees when its weight holds s and R. R None: no
    rotation (then it is ScaledQuantizer)."""

    def __init__(self, conv, s, R, lo, hi, bits):
        self.dim = 1 if conv else -1
        self.s = s.reshape((1, -1, 1, 1) if conv else (-1,))
        self.R, self.lo, self.hi, self.bits = R, lo, hi, bits

    def __call__(self, module, inputs):
        x, *rest = inputs
        v = x.float() / self.s
        v = v if self.R is None else rotate(v, self.R, self.dim)
        v = fake_quant(v, self.lo, self.hi, self.bits)
        v = v if self.R is None else rotate(v, self.R.T, self.dim)
        return ((v * self.s).to(x.dtype), *rest)

def energy(w):
    return w.transpose(0, 1).flatten(1).square().sum(1)   # per input channel

def plan(w, sample, w_bits, a_bits, R, strengths):
    """Quantization of a kept layer: the strength with the smallest expected relative error of the output (errors of
    different channels, and of weights and inputs, taken as independent, as in quant_calib.choose), in the basis
    that the integer kernel sees. Returns (noise, strength, effective weight, quantizer arguments)."""

    span = torch.maximum(sample.amax(0), -sample.amin(0))
    total, best = (sample.square().mean(0) * energy(w)).sum().clamp_min(1e-12), None
    for strength in strengths:
        s = channel_scale(span, strength)
        v, ws = sample / s, w * along_inputs(s, w)
        if R is not None:
            v, ws = v @ R, rotate(ws, R, 1)
        lo, hi, _ = best_range(v, v.amin(0).clamp_max(0), v.amax(0).clamp_min(0), a_bits, per_channel=False)
        err = (fake_quant(v, lo, hi, a_bits) - v).square().mean(0)
        wq = quant_weight(ws, w_bits)
        noise = (((err * energy(wq)).sum() + (v.square().mean(0) * energy(wq - ws)).sum()) / total).item()
        if best is None or noise < best[0]:
            back = wq if R is None else rotate(wq, R.T, 1)
            best = noise, strength, back / along_inputs(s, w), (s, R, lo, hi, a_bits)
    return best

class RangeObserver:
    """Forward pre-hook: smallest and largest value of (x / s) R over the calls."""

    def __init__(self, conv, s, R):
        self.dim, self.s, self.R, self.lo, self.hi = 1 if conv else -1, s.reshape((1, -1, 1, 1) if conv else (-1,)), R, None, None

    def __call__(self, module, inputs):
        v = rotate(inputs[0].detach().float() / self.s, self.R, self.dim)
        lo, hi = v.amin().clamp_max(0), v.amax().clamp_min(0)
        self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
        self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)

def full_range(bench, layers, plans, samples, mode):
    """The ranges of plan() come from the sampled positions only, which miss the extremes of the 512 x 512 inputs of the
    decoder: the rotated inputs are observed again on the calibration images (the layers with their fp16 weights and
    no quantization, as in the first pass) and the range is searched up to their full extent."""

    observers = {n: RangeObserver(is_conv(m), plans[n, mode][1][0], plans[n, mode][1][1]) for n, m in layers.items()}
    hooks = [m.register_forward_pre_hook(observers[n]) for n, m in layers.items()]
    for lq, _ in bench.batches(bench.calib, size=1):
        bench.outputs(lq)
    for h in hooks:
        h.remove()
    for n, o in observers.items():
        w_eff, (s, R, _, _, bits) = plans[n, mode]
        v = (samples[n].cuda() / s) @ R
        lo, hi, _ = best_range(v, o.lo, o.hi, bits, per_channel=False)
        plans[n, mode] = w_eff, (s, R, lo, hi, bits)
