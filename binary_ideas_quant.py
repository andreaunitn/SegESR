"""
Three ideas from related methods, cheap tests without training on a mixed-precision run (roadmap: binary-vae8,
binary-sparse, binary-rot-a4). One job, the model loaded once; measured as binary_act_quant.py does (validation images
of train.py, LPIPS against full-precision FreqOrtho-SR).

sparse  (BiMaCoSR) the blocks the run keeps in fp16 (mix_hr: the high resolutions) at 1 bit, plus two full-precision
        branches: the largest p% of the weights of each layer as they are (sparse) and the rank-r SVD of the error that
        is left (low rank). Against the same blocks at 8 and 4 bits, by size of the UNet. All inputs in fp16, so that
        only the weights differ.
rot     (QuantFace, TRecQ-DM) inputs at 4 bits after an orthogonal rotation R of the input channels: x W^T = (x R)(W R)^T.
        R: a randomized Hadamard matrix, times a random orthogonal one for the odd part of the channel count (320 =
        5 x 64); no storage. Kept blocks: W R at 8 or 4 bits, x R at 4 bits, with or without the per-channel scaling of
        binary_hr_quant.py before the rotation (QuantFace: scaling, then rotation), strength chosen per layer.
        1-bit layers: sign(W) R is not binary, so their rotation is only emulated (x -> Q(x R) R^T), an upper bound valid
        only if 1-bit weights in the rotated basis are as good as the plain ones. That is measured from the
        full-precision weights and LoRAs, as at step 0 of the run: alpha sign(W) against alpha' sign(W R) R^T.
vae8    (PassionSR) the VAE at 8 bits on top of the W8A8 UNet of binary_lowbit.py (read from
        <runs>/../binary_lowbit/<run>/binary_w8a8.pt): weights at 8 bits, one step per output channel, inputs at 8 bits,
        one range per layer, with the per-channel scaling of binary_hr_quant.py. Not quantized: encoder.conv_in,
        decoder.conv_out, quant_conv, post_quant_conv, products between activations in the attention. The decoder also
        with the rotation of the rot test (rot, srot; ranges up to the full extent of the rotated inputs, see
        full_range), and without its last block (up_blocks.3, 512 x 512), to see where its loss is.

Ranges of the rot test come from the sampled inputs (rotated inputs have no observed range); the w8a8 row checks that
this reproduces full-w8a8-b8 of binary_hr_quant.py. Quantization is simulated, as in the other tests.

Rules, fixed before the results (LPIPS against the full-precision output):
  sparse  passed if a configuration no larger than the 4-bit blocks has a lower LPIPS than them;
  rot     w4a4 trainable if w4a4-srot is at most the value of step 0 (the 4-bit inputs were 0.35 without rotation);
          w8a4 free if w8a4-srot is at most FREE_RISE above w8a8; 1-bit basis usable if bin0-rot is at most FREE_RISE
          above bin0-plain (otherwise the binrot rows do not count);
  vae8    passed if vae-w8a8 (or vae-w8a8-srot) is at most VAE_MAX_RISE above vae-none; the decoder alone, if its
          best quantization (plain scaling, rot or srot) is.

Usage (from the repository root; on the cluster: TEST=ideas sbatch cluster/binary_act_quant.sh):
  python binary_ideas_quant.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_ideas/mix_hr
  python binary_ideas_quant.py --tests vae8 --run ... --out preset/train_output/binary_ideas/mix_hr_vae
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from binary_act_quant import Bench, Observer, best_range, is_conv, parse_args
from binary_hr_quant import FP, STRENGTHS, InputRanges, channel_scale, choose, unet_megabytes
from segesr.binary import alpha_of, build_freqortho, binarizable, lora_parameters, signs
from segesr.lowbit import along_inputs, fake_quant, load_lowbit, quant_weight

FREE_RISE = 0.02
VAE_MAX_RISE = 0.01
SPARSE = [(0, 0), (0.5, 0), (2, 0), (0, 32), (0, 128), (0.5, 32), (2, 32), (2, 128)]   # (percent, rank)
ROT = {f"w{w}a{a}{k}{b}": (w, a, k.strip("-") or "smooth", b.strip("-") or "plain")
       for w, a, k, b in ((8, 8, "", ""), (8, 4, "", ""), (8, 4, "-rot", ""), (8, 4, "-srot", ""), (8, 4, "-srot", "-binrot"),
                          (4, 4, "", ""), (4, 4, "-rot", ""), (4, 4, "-srot", ""), (4, 4, "-srot", "-binrot"))}
VAE_SKIP = ("encoder.conv_in", "decoder.conv_out", "quant_conv", "post_quant_conv")

# ---------------------------------------------------------------- rotation

def hadamard(n):
    h = torch.ones(1, 1)
    while len(h) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return h / math.sqrt(n)

def rotation(channels, seed=0):
    """Orthogonal channels x channels matrix: random signs x (random orthogonal of the odd part kron Hadamard)."""

    two = channels & -channels
    g = torch.Generator().manual_seed(seed * 100003 + channels)
    q, r = torch.linalg.qr(torch.randn(channels // two, channels // two, generator=g, dtype=torch.float64))
    q = (q * torch.sign(torch.diagonal(r))).contiguous()
    flips = torch.where(torch.rand(channels, generator=g) < 0.5, -1.0, 1.0).double()
    return (flips[:, None] * torch.kron(q, hadamard(two).double())).float()

def rotate(t, R, dim):
    """t times R along dimension dim (the input channels)."""
    return (t.movedim(dim, -1) @ R.to(t.device, t.dtype)).movedim(-1, dim)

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
    different channels, and of weights and inputs, taken as independent, as in binary_hr_quant.choose), in the basis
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

# ---------------------------------------------------------------- sparse and low-rank branches

def sparse_lowrank(w, percent, rank):
    """(approximation, bytes): 1-bit weights (alpha per output channel) where the sparse branch is not, the largest
    `percent` of |w| kept in full precision, and the rank-`rank` SVD of the error left."""

    flat = w.detach().float().flatten(1)
    out, inputs = flat.shape
    keep = torch.zeros(flat.numel(), dtype=torch.bool, device=flat.device)
    k = round(percent / 100 * flat.numel())
    if k:
        keep[flat.abs().flatten().topk(k).indices] = True
    keep = keep.reshape(flat.shape)
    rest = torch.where(keep, 0.0, flat)
    alpha = rest.abs().sum(1, keepdim=True) / (~keep).sum(1, keepdim=True).clamp_min(1)
    approx = torch.where(keep, flat, alpha * signs(rest))
    if rank:
        u, sv, vh = torch.linalg.svd(flat - approx, full_matrices=False)
        approx = approx + (u[:, :rank] * sv[:rank]) @ vh[:rank]
    size = flat.numel() / 8 + 2 * out + 6 * k + 2 * rank * (out + inputs)   # fp16 values with int32 positions
    return approx.reshape(w.shape), size

def unet_mb(unet, layers, binary, kept_bytes):
    """Size of the UNet: fp16, the 1-bit layers as in binary_hr_quant.unet_megabytes, the kept ones in kept_bytes."""

    size = 2 * sum(p.numel() for p in unet.parameters())
    for n, m in layers.items():
        if n in binary:
            size += m.weight.numel() * (1 / 8 - 2) + 2 * m.weight.shape[0]
        elif n in kept_bytes:
            size += kept_bytes[n] - 2 * m.weight.numel()
    return size / 1e6

# ---------------------------------------------------------------- tests

def evaluate(bench, name, results, **extra):
    results[name] = {**extra, **bench.evaluate()}
    print(name, json.dumps(results[name]), flush=True)

@torch.no_grad()
def test_sparse(bench, original):
    layers, kept, results = bench.layers, list(original), {}
    for bits in (8, 4):
        for n in kept:
            layers[n].weight.copy_(quant_weight(original[n].cuda().float(), bits))
        evaluate(bench, f"hr-w{bits}", results, unet_mb=unet_megabytes(bench.model.unet, layers, bench.binary,
                                                                       set(kept), bits, FP))
    for percent, rank in SPARSE:
        sizes = {}
        for n in kept:
            approx, sizes[n] = sparse_lowrank(original[n].cuda(), percent, rank)
            layers[n].weight.copy_(approx)
        evaluate(bench, f"hr-b1-s{percent}-r{rank}", results, percent=percent, rank=rank,
                 unet_mb=unet_mb(bench.model.unet, layers, bench.binary, sizes))
    for n in kept:
        layers[n].weight.copy_(original[n])
    w4 = results["hr-w4"]
    better = [k for k, r in results.items() if k.startswith("hr-b1") and r["unet_mb"] <= w4["unet_mb"]
              and r["lpips_fp"] < w4["lpips_fp"]]
    return results, {"better_than_w4": better, "passed": bool(better)}

@torch.no_grad()
def test_rot(bench, original, samples, step0):
    layers, binary, results, rotations = bench.layers, bench.binary, {}, {}

    def R_of(channels):
        if channels not in rotations:
            rotations[channels] = rotation(channels).cuda()
        return rotations[channels]

    for name, (w_bits, a_bits, kept_mode, bin_mode) in ROT.items():
        start, handles, noise = time.time(), [], []
        for n, m in layers.items():
            sample = samples[n].cuda()
            R = R_of(sample.shape[1])
            if n in binary:
                rot = bin_mode == "binrot"
                v = sample @ R if rot else sample
                lo, hi, _ = best_range(v, v.amin(0).clamp_max(0), v.amax(0).clamp_min(0), a_bits, per_channel=False)
                args = torch.ones(sample.shape[1], device="cuda"), R if rot else None, lo, hi, a_bits
            else:
                strengths = (0.0,) if kept_mode == "rot" else STRENGTHS
                e, _, w_eff, args = plan(original[n].cuda().float(), sample, w_bits, a_bits,
                                         None if kept_mode == "smooth" else R, strengths)
                m.weight.copy_(w_eff)
                noise.append(e)
            handles.append(m.register_forward_pre_hook(RotQuantizer(is_conv(m), *args)))
        evaluate(bench, name, results, kept_noise=sum(noise) / len(noise), calib_s=time.time() - start,
                 unet_mb=unet_megabytes(bench.model.unet, layers, binary, set(original), w_bits, a_bits))
        for h in handles:
            h.remove()
        for n in original:
            layers[n].weight.copy_(original[n])

    # the basis of the 1-bit weights, from the full-precision model as at step 0 of the run
    cfg = json.loads((Path(bench.args.run) / "config.json").read_text())
    fp = build_freqortho(cfg["init_weights"], cfg["sd_path"])
    fp_weights = {n: m.weight.detach().float().cpu() for n, m in binarizable(fp.unet) if n in binary}
    fp_lora = {n: p.detach().cpu() for n, p in lora_parameters(fp.unet).items()}
    del fp
    torch.cuda.empty_cache()
    lora = lora_parameters(bench.model.unet)
    trained = {n: layers[n].weight.detach().cpu().clone() for n in binary}, {n: p.detach().cpu().clone() for n, p in lora.items()}
    for n, p in lora.items():
        p.copy_(fp_lora[n])
    for basis in ("plain", "rot"):
        for n in binary:
            w = fp_weights[n].cuda()
            if basis == "rot":
                R = R_of(w.shape[1])
                wr = rotate(w, R, 1)
                w = rotate(alpha_of(wr) * signs(wr), R.T, 1)
            else:
                w = alpha_of(w) * signs(w)
            layers[n].weight.copy_(w)
        evaluate(bench, f"bin0-{basis}", results)
    for n in binary:
        layers[n].weight.copy_(trained[0][n])
    for n, p in lora.items():
        p.copy_(trained[1][n])

    base = results["w8a8"]["lpips_fp"]
    rules = {"w8a8_check": base, "step0": step0["lpips_fp"],
             "bin0_reproduces_step0": abs(results["bin0-plain"]["lpips_fp"] - step0["lpips_fp"]) <= 0.005,
             "w4a4_trainable": results["w4a4-srot"]["lpips_fp"] <= step0["lpips_fp"],
             "w8a4_free": results["w8a4-srot"]["lpips_fp"] <= base + FREE_RISE,
             "binary_basis_usable": results["bin0-rot"]["lpips_fp"] <= results["bin0-plain"]["lpips_fp"] + FREE_RISE}
    return results, rules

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

@torch.no_grad()
def test_vae8(bench, original, lowbit_path):
    unet, vae, results = bench.model.unet, bench.model.vae, {}
    handles = load_lowbit(unet, torch.load(lowbit_path, map_location="cpu", weights_only=True))
    layers = {n: m for n, m in vae.named_modules()
              if isinstance(m, (nn.Linear, nn.Conv2d)) and not n.startswith(VAE_SKIP)}
    evaluate(bench, "vae-none", results)

    observers = {n: Observer(is_conv(m), bench.args.positions) for n, m in layers.items()}
    hooks = [m.register_forward_pre_hook(observers[n]) for n, m in layers.items()]
    for lq, _ in bench.batches(bench.calib, size=1):
        bench.outputs(lq)
    for h in hooks:
        h.remove()
    vae_w = {n: m.weight.detach().clone() for n, m in layers.items()}
    plans, samples, rotations = {}, {}, {}
    for n, o in observers.items():
        samples[n] = torch.cat(o.rows)
        o.rows.clear()
        ranges = InputRanges(samples[n].cuda(), o.lo, o.hi, 8)
        for plain in (False, True):
            _, strength, wq = choose(vae_w[n].float(), ranges, 8, (0.0,) if plain else STRENGTHS)
            s, lo, hi = ranges.options[strength][:3]
            plans[n, "plain" if plain else "smooth"] = wq.to(vae_w[n].dtype), (s, None, lo, hi, 8)
    decoder = [n for n in layers if n.startswith("decoder.")]
    for mode in ("rot", "srot"):
        for n in decoder:
            channels = samples[n].shape[1]
            if channels not in rotations:
                rotations[channels] = rotation(channels).cuda()
            _, _, w_eff, args = plan(vae_w[n].float(), samples[n].cuda(), 8, 8, rotations[channels],
                                     (0.0,) if mode == "rot" else STRENGTHS)
            plans[n, mode] = w_eff.to(vae_w[n].dtype), args
        full_range(bench, {n: layers[n] for n in decoder}, plans, samples, mode)

    vae_mb = 2 * sum(p.numel() for p in vae.parameters()) / 1e6
    configs = {"vae-enc-w8a8": {n: "smooth" for n in layers if n.startswith("encoder.")},
               "vae-dec-w8a8": {n: "smooth" for n in decoder},
               "vae-w8a8": {n: "smooth" for n in layers},
               "vae-w8a8-plain": {n: "plain" for n in layers},
               "vae-dec-w8a8-no-up3": {n: "smooth" for n in decoder if not n.startswith("decoder.up_blocks.3.")},
               "vae-dec-w8a8-rot": {n: "rot" for n in decoder},
               "vae-dec-w8a8-srot": {n: "srot" for n in decoder}}
    configs["vae-w8a8-srot"] = {**configs["vae-enc-w8a8"], **configs["vae-dec-w8a8-srot"]}
    for name, chosen in configs.items():
        quant_hooks = []
        for n, mode in chosen.items():
            w_eff, args = plans[n, mode]
            layers[n].weight.copy_(w_eff)
            quant_hooks.append(layers[n].register_forward_pre_hook(RotQuantizer(is_conv(layers[n]), *args)))
        saved = sum(layers[n].weight.numel() - 2 * sum(layers[n].weight.shape[:2]) for n in chosen) / 1e6
        evaluate(bench, name, results, layers=len(chosen), vae_mb=vae_mb - saved)
        for h in quant_hooks:
            h.remove()
        for n in chosen:
            layers[n].weight.copy_(vae_w[n])
    for h in handles:
        h.remove()
    for n, w in original.items():
        bench.layers[n].weight.copy_(w)

    rise = {k: r["lpips_fp"] - results["vae-none"]["lpips_fp"] for k, r in results.items() if k != "vae-none"}
    best_decoder = min(("vae-dec-w8a8", "vae-dec-w8a8-rot", "vae-dec-w8a8-srot"), key=rise.get)
    return results, {"rise": rise, "passed": min(rise["vae-w8a8"], rise["vae-w8a8-srot"]) <= VAE_MAX_RISE,
                     "decoder_passed": rise[best_decoder] <= VAE_MAX_RISE, "best_decoder": best_decoder}

@torch.no_grad()
def main(argv=None):
    import argparse
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--tests", default="sparse,rot,vae8", help="Comma-separated subset of sparse, rot, vae8.")
    picked, rest = pick.parse_known_args(argv)
    tests = picked.tests.split(",")
    if not set(tests) <= {"sparse", "rot", "vae8"}:
        raise SystemExit(f"unknown tests: {picked.tests}")
    args = parse_args(rest, __doc__)
    run = Path(args.run)
    lowbit_path = run.parent.parent / "binary_lowbit" / run.name / "binary_w8a8.pt"
    if not lowbit_path.exists():
        raise SystemExit(f"{lowbit_path} not found: run binary_lowbit.py first")
    bench = Bench(args)
    original = {n: m.weight.detach().clone() for n, m in bench.layers.items() if n not in bench.binary}
    if not original:
        raise SystemExit(f"{args.run}: no layer is kept in fp16")

    samples = {}
    if {"sparse", "rot"} & set(tests):
        for n, o in bench.observe().items():
            samples[n] = torch.cat(o.rows)
            o.rows.clear()
        print(f"inputs of {len(samples)} layers sampled, {time.time() - bench.start:.0f} s", flush=True)

    results, rules = {}, {}
    for test, run_test in (("sparse", lambda: test_sparse(bench, original)),
                           ("rot", lambda: test_rot(bench, original, samples, bench.zero_shot)),
                           ("vae8", lambda: test_vae8(bench, original, lowbit_path))):
        if test not in tests:
            continue
        results[test], rules[test] = run_test()
        print(test, json.dumps(rules[test]), f"{time.time() - bench.start:.0f} s", flush=True)
        bench.save(args.out, results=results, rules=rules, lowbit=str(lowbit_path))

if __name__ == "__main__":
    main()
