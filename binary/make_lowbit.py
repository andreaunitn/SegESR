"""
Low-bit checkpoints of a mixed-precision run, without training (roadmap: binary-lowbit).

The run (mix_hr) has 1-bit weights except in the blocks it keeps in fp16. This script fixes the quantization of those
blocks and of the inputs of every layer as binary/quick_tests/hr_quant.py did in its test, writes it in the format of
segesr/lowbit.py and scores the written file on the validation images. The files are read by test.py (benchmarks) and
by train.py --lowbit (training).

Configurations (weights of the kept blocks, their inputs, inputs of the 1-bit layers):
  w8a8     8, 8, 8 bits: no loss in the test
  w4a8     4, 8, 8 bits, cross-attention of the kept blocks at 8 bits (the most fragile group at 4): needs training
  w4a8b4   the same, with the inputs of the 1-bit layers at 4 bits
  w4a4r    4, 4, 4 bits, the kept blocks with scaling and rotation of their inputs, chosen per layer as in the rot test
           of binary/quick_tests/ideas.py (whose ranges, from the sampled inputs, it also uses: it reproduces w4a4-srot), the
           1-bit layers without rotation (roadmap: binary-rot-a4); and the VAE (encoder and decoder) at 8 bits (weights
           and inputs, with scaling, as vae-w8a8 in the vae8 test; roadmap: binary-vae8), fixed

Usage (from the repository root; on the cluster: cluster/binary/make_lowbit.sh):
  python binary/make_lowbit.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_lowbit/mix_hr
  python binary/make_lowbit.py --configs w4a4r --run preset/train_output/binary/mix_hr --out preset/train_output/binary_lowbit/mix_hr_rot
(--configs: the default writes w8a8, w4a8 and w4a8b4; another --out keeps the files already written.)
Outputs: <out>/binary_<configuration>.pt and <out>/results.json.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for segesr and train
from segesr.binary import type_group
from segesr.lowbit import along_inputs, load_lowbit, pack_input, pack_weight, rotate, rotation, weight_step
from segesr.quant_calib import (STRENGTHS, VAE_SKIP, Bench, InputRanges, Observer, best_range, choose, is_conv,
                                parse_args, plan)

CONFIGS = {"w8a8": (8, 8, 8, ()), "w4a8": (4, 8, 8, ("attn2",)), "w4a8b4": (4, 8, 4, ("attn2",))}
ROTATED = {"w4a4r": (4, 4, ("encoder.", "decoder."))}   # weight bits, input bits, parts of the VAE at 8 bits
ROTATION_SEED = 0

def vae_quantization(bench, parts):
    """`vae` entry of a checkpoint: the VAE layers in `parts` at 8 bits (weights and inputs, scaling chosen per layer
    as in binary/quick_tests/hr_quant.py), calibrated on the calibration images."""

    vae = bench.model.vae
    layers = {n: m for n, m in vae.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))
              and not n.startswith(VAE_SKIP) and n.startswith(parts)}
    observers = {n: Observer(is_conv(m), bench.args.positions) for n, m in layers.items()}
    hooks = [m.register_forward_pre_hook(observers[n]) for n, m in layers.items()]
    for lq, _ in bench.batches(bench.calib, size=1):
        bench.outputs(lq)
    for h in hooks:
        h.remove()
    out = {"inputs": {}, "weights": {}}
    for n, o in observers.items():
        ranges = InputRanges(torch.cat(o.rows).cuda(), o.lo, o.hi, 8)
        o.rows.clear()
        w = layers[n].weight.float()
        _, strength, _ = choose(w, ranges, 8)
        s, lo, hi, _ = ranges.options[strength]
        out["inputs"][n] = pack_input(lo, hi, 8, s)
        out["weights"][n] = pack_weight(w, s, weight_step(w * along_inputs(s, w), 8), 8)
    return out

@torch.no_grad()
def main(argv=None):
    import argparse
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--configs", default=" ".join(CONFIGS), help="Space-separated configurations to write.")
    picked, rest = pick.parse_known_args(argv)
    wanted = picked.configs.split()
    if not set(wanted) <= {*CONFIGS, *ROTATED}:
        raise SystemExit(f"unknown configurations: {picked.configs}")
    configs = {c: v for c, v in CONFIGS.items() if c in wanted}
    rotated = {c: v for c, v in ROTATED.items() if c in wanted}
    args = parse_args(rest, __doc__)
    bench = Bench(args)
    out, unet = Path(args.out), bench.model.unet
    out.mkdir(parents=True, exist_ok=True)
    source = torch.load(Path(args.run) / "checkpoints" / f"binary_{args.step}.pt", map_location="cpu", weights_only=True)
    checkpoints = {c: {**source, "format": "lowbit-v1", "inputs": {}, "weights": {},
                       "source": {"run": args.run, "step": args.step}} for c in [*configs, *rotated]}
    rotations = {}
    kept = [n for n in bench.layers if n not in bench.binary]
    if not kept:
        raise SystemExit(f"{args.run}: no layer is kept in fp16")

    for name, o in bench.observe().items():
        sample = torch.cat(o.rows).cuda()
        o.rows.clear()
        for c, (w_bits, a_bits, _) in rotated.items():
            if name in bench.binary:
                lo, hi, _ = best_range(sample, sample.amin(0).clamp_max(0), sample.amax(0).clamp_min(0), a_bits,
                                       per_channel=False)
                checkpoints[c]["inputs"][name] = pack_input(lo, hi, a_bits)
                continue
            channels = sample.shape[1]
            if channels not in rotations:
                rotations[channels] = rotation(channels, ROTATION_SEED).cuda()
            w, R = bench.layers[name].weight.float(), rotations[channels]
            _, _, _, (s, _, lo, hi, _) = plan(w, sample, w_bits, a_bits, R, STRENGTHS)
            step = weight_step(rotate(w * along_inputs(s, w), R, 1), w_bits)
            checkpoints[c]["inputs"][name] = pack_input(lo, hi, a_bits, s, ROTATION_SEED)
            checkpoints[c]["weights"][name] = pack_weight(w, s, step, w_bits, R)
        done = {}
        for c, (w_bits, a_bits, low_bits, eight) in configs.items():
            if name in bench.binary:
                if low_bits not in done:
                    done[low_bits] = pack_input(*best_range(sample, o.lo, o.hi, low_bits, per_channel=False)[:2], low_bits)
                checkpoints[c]["inputs"][name] = done[low_bits]
                continue
            bits = 8 if type_group(name) in eight else w_bits
            if (bits, a_bits) not in done:
                w, ranges = bench.layers[name].weight.float(), InputRanges(sample, o.lo, o.hi, a_bits)
                _, strength, _ = choose(w, ranges, bits)
                s, lo, hi, _ = ranges.options[strength]
                step = weight_step(w * along_inputs(s, w), bits)
                done[bits, a_bits] = pack_input(lo, hi, a_bits, s), pack_weight(w, s, step, bits)
            checkpoints[c]["inputs"][name], checkpoints[c]["weights"][name] = done[bits, a_bits]

    for c, (_, _, parts) in rotated.items():
        if parts:
            checkpoints[c]["vae"] = vae_quantization(bench, parts)

    original = {n: bench.layers[n].weight.detach().cpu().clone() for n in kept}
    vae = bench.model.vae or torch.nn.Module()   # AdcSR has no VAE
    vae_original = {n: p.detach().clone() for n, p in vae.named_parameters()}
    results = {}
    for c, content in checkpoints.items():
        path = out / f"binary_{c}.pt"
        torch.save(content, f"{path}.tmp")
        Path(f"{path}.tmp").replace(path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        handles = load_lowbit(unet, saved) + load_lowbit(vae, saved.get("vae", {}))
        results[c] = {"file_mb": path.stat().st_size / 1e6, "vae_layers": len(saved.get("vae", {}).get("weights", {})),
                      **bench.evaluate()}
        for h in handles:
            h.remove()
        for n in kept:
            bench.layers[n].weight.copy_(original[n])
        with torch.no_grad():
            for n, p in vae.named_parameters():
                p.copy_(vae_original[n])
        print(c, json.dumps(results[c]), flush=True)
    bench.save(out, results=results)

if __name__ == "__main__":
    main()
