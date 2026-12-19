"""
Low-bit checkpoints of a mixed-precision run, without training (roadmap: binary-lowbit).

The run (mix_hr) has 1-bit weights except in the blocks it keeps in fp16. This script fixes the quantization of those
blocks and of the inputs of every layer as binary_hr_quant.py did in its test, writes it in the format of
segesr/lowbit.py and scores the written file on the validation images. The files are read by test.py (benchmarks) and
by train.py --lowbit (training).

Configurations (weights of the kept blocks, their inputs, inputs of the 1-bit layers):
  w8a8     8, 8, 8 bits: no loss in the test
  w4a8     4, 8, 8 bits, cross-attention of the kept blocks at 8 bits (the most fragile group at 4): needs training
  w4a8b4   the same, with the inputs of the 1-bit layers at 4 bits

Usage (from the repository root; on the cluster: cluster/binary_lowbit.sh):
  python binary_lowbit.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_lowbit/mix_hr
Outputs: <out>/binary_<configuration>.pt and <out>/results.json.
"""

import json
from pathlib import Path

import torch

from binary_act_quant import Bench, best_range, parse_args
from binary_hr_quant import InputRanges, choose
from segesr.binary import type_group
from segesr.lowbit import along_inputs, load_lowbit, pack_input, pack_weight, weight_step

CONFIGS = {"w8a8": (8, 8, 8, ()), "w4a8": (4, 8, 8, ("attn2",)), "w4a8b4": (4, 8, 4, ("attn2",))}

@torch.no_grad()
def main(argv=None):
    args = parse_args(argv, __doc__)
    bench = Bench(args)
    out, unet = Path(args.out), bench.model.unet
    out.mkdir(parents=True, exist_ok=True)
    source = torch.load(Path(args.run) / "checkpoints" / f"binary_{args.step}.pt", map_location="cpu", weights_only=True)
    checkpoints = {c: {**source, "format": "lowbit-v1", "inputs": {}, "weights": {},
                       "source": {"run": args.run, "step": args.step}} for c in CONFIGS}
    kept = [n for n in bench.layers if n not in bench.binary]
    if not kept:
        raise SystemExit(f"{args.run}: no layer is kept in fp16")

    for name, o in bench.observe().items():
        sample = torch.cat(o.rows).cuda()
        o.rows.clear()
        done = {}
        for c, (w_bits, a_bits, low_bits, eight) in CONFIGS.items():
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

    original = {n: bench.layers[n].weight.detach().cpu().clone() for n in kept}
    results = {}
    for c, content in checkpoints.items():
        path = out / f"binary_{c}.pt"
        torch.save(content, f"{path}.tmp")
        Path(f"{path}.tmp").replace(path)
        handles = load_lowbit(unet, torch.load(path, map_location="cpu", weights_only=True))
        results[c] = {"file_mb": path.stat().st_size / 1e6, **bench.evaluate()}
        for h in handles:
            h.remove()
        for n in kept:
            bench.layers[n].weight.copy_(original[n])
        print(c, json.dumps(results[c]), flush=True)
    bench.save(out, results=results)

if __name__ == "__main__":
    main()
