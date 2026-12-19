"""
Low-bit weights and activations in the blocks that a mixed-precision run keeps in fp16, cheap test without training
(roadmap: binary).

Question: mix_hr has 1-bit weights except in its high-resolution blocks (down0, down1, up2, up3), which hold most of its
size and of its full-precision operations. How far can those blocks go down, to 8 or 4 bits, before training is needed?
binary_act_quant.py showed that their inputs do not stand 4 bits with one range per layer, because of a few channels
with large values.

Here the kept layers have real weights, so the scale of each input channel can be moved into them (as in SmoothQuant):
W x = (W s)(x / s), with s = span^strength, span the calibrated largest value of each channel. x / s is quantized with
one range per layer and W s with one symmetric scale per output channel, which is what an integer kernel computes. The
strength (0: no scaling) is chosen per layer, as the one with the smallest expected error of the output on the
calibration images; "plain" configurations force 0. The 1-bit layers cannot do this (their weights are +-1) and keep one
range per layer. Quantization is simulated. Not quantized, as in binary_act_quant.py: conv_in, conv_out, time
embedding, LoRAs, biases, products between activations in the attention.

Configurations:
  hr-w<b>a<b>[-plain]      only the kept layers (a16: inputs in fp16); the activations of the 1-bit layers stay in fp16
  full-w<b>a<b>-b<b>       the same, and the activations of the 1-bit layers at b<b> bits
  <group>-w4a4             only the kept layers of that group, to see where the loss is

Rules, fixed before the results, on LPIPS against the full-precision output, for each "full" configuration:
  free: at most FREE_RISE above the run itself: no training needed;
  trainable: at most the value the run had at step 0 (a loss of that size was recovered by its training).
Otherwise the configuration is dropped.

Usage (from the repository root; on the cluster: TEST=hr sbatch cluster/binary_act_quant.sh):
  python binary_hr_quant.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_hr/mix_hr
"""

import json
import time

import torch

from binary_act_quant import Bench, Quantizer, best_range, fake_quant, is_conv, parse_args
from segesr.binary import TYPE, position_group, type_group

FREE_RISE = 0.02
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
FP = 16

def quant_weight(w, bits, steps=24):
    """Symmetric grid of 2^bits - 1 values per output channel, with the scale of smallest squared error."""

    flat = w.flatten(1)
    top, n = flat.abs().amax(1, keepdim=True).clamp_min(1e-12), 2 ** (bits - 1) - 1
    best, out = torch.full_like(top, float("inf")), flat.clone()
    for f in torch.linspace(1, 0.2, steps, device=w.device):
        scale = top * f / n
        q = torch.round(flat / scale).clamp(-n, n) * scale
        err = (q - flat).square().mean(1, keepdim=True)
        out, best = torch.where(err < best, q, out), torch.minimum(err, best)
    return out.view_as(w)

def along_inputs(v, w):
    return v.reshape(1, -1, *[1] * (w.dim() - 2))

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

# ---------------------------------------------------------------- configurations

def configurations():
    """name -> (group or None, weight bits, input bits, input bits of the 1-bit layers, plain)"""

    out = {f"hr-w{w}a{a}": (None, w, a, FP, False) for w, a in ((8, 16), (4, 16), (8, 8), (4, 8), (8, 4), (4, 4))}
    out.update({f"hr-w{b}a{b}-plain": (None, b, b, FP, True) for b in (8, 4)})
    out.update({f"full-w{w}a{a}-b{b}": (None, w, a, b, False) for w, a, b in ((8, 8, 8), (4, 8, 8), (4, 8, 4), (4, 4, 4))})
    out.update({f"{g}-w4a4": (g, 4, 4, FP, False) for g in ("down0", "down1", "up2", "up3", *TYPE)})
    return out

def in_group(name, group):
    return group is None or group in (position_group(name), type_group(name))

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

def verdict(results, base, zero_shot):
    out = {}
    for name, r in results.items():
        if name.startswith("full-"):
            rise = r["lpips_fp"] - base["lpips_fp"]
            out[name] = {"rise": rise, "unet_mb": r["unet_mb"], "outcome": "free" if rise <= FREE_RISE else
                         "trainable" if r["lpips_fp"] <= zero_shot["lpips_fp"] else "dropped"}
    return out

# ---------------------------------------------------------------- test

@torch.no_grad()
def main(argv=None):
    args = parse_args(argv, __doc__)
    bench = Bench(args)
    layers, binary = bench.layers, bench.binary
    kept = [n for n in layers if n not in binary]
    if not kept:
        raise SystemExit(f"{args.run}: no layer is kept in fp16")
    original = {n: layers[n].weight.detach().cpu().clone() for n in kept}

    low, plans, report = {}, {}, {}   # inputs of the 1-bit layers; weights and inputs of the kept ones
    wanted = sorted({(w, a, plain) for _, w, a, _, plain in configurations().values()})
    for name, o in bench.observe().items():
        sample = torch.cat(o.rows).cuda()
        o.rows.clear()
        if name in binary:
            for bits in (8, 4):
                low[name, bits] = best_range(sample, o.lo, o.hi, bits, per_channel=False)[:2]
            continue
        w, ranges, report[name] = original[name].cuda().float(), {}, {}
        for w_bits, a_bits, plain in wanted:
            if a_bits not in ranges:
                ranges[a_bits] = InputRanges(sample, o.lo, o.hi, a_bits)
            noise, strength, wq = choose(w, ranges[a_bits], w_bits, (0.0,) if plain else STRENGTHS)
            plans[name, w_bits, a_bits, plain] = wq.cpu().to(original[name].dtype), ranges[a_bits].options[strength][:3]
            report[name][f"w{w_bits}a{a_bits}{'-plain' if plain else ''}"] = {"noise": noise, "strength": strength}
    print(f"{len(kept)} kept layers calibrated on {len(bench.calib)} images, {time.time() - bench.start:.0f} s", flush=True)

    results = {}
    for name, (group, w_bits, a_bits, low_bits, plain) in configurations().items():
        chosen, handles = [n for n in kept if in_group(n, group)], []
        for n in chosen:
            wq, (s, lo, hi) = plans[n, w_bits, a_bits, plain]
            layers[n].weight.copy_(wq)
            if a_bits < FP:
                handles.append(layers[n].register_forward_pre_hook(ScaledQuantizer(is_conv(layers[n]), s, lo, hi, a_bits)))
        if low_bits < FP:
            handles += [layers[n].register_forward_pre_hook(Quantizer(is_conv(layers[n]), *low[n, low_bits], low_bits))
                        for n in layers if n in binary]
        results[name] = {"layers": len(chosen), "unet_mb": unet_megabytes(
            bench.model.unet, layers, binary, set(chosen), w_bits, a_bits), **bench.evaluate()}
        for h in handles:
            h.remove()
        for n in chosen:
            layers[n].weight.copy_(original[n])
        print(name, json.dumps(results[name]), flush=True)

    rules = verdict(results, bench.base, bench.zero_shot)
    print(json.dumps(rules, indent=1), flush=True)
    bench.save(args.out, results=results, rules=rules, layers=report)

if __name__ == "__main__":
    main()
