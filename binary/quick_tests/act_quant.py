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

Usage (from the repository root; on the cluster: cluster/binary/quick_tests.sh):
  python binary/quick_tests/act_quant.py --run preset/train_output/binary/mix_hr --out preset/train_output/binary_act/mix_hr
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, for segesr and train
from segesr.binary import GROUPS, position_group, type_group
from segesr.quant_calib import Bench, Quantizer, best_range, is_conv, parse_args

A8_MAX_RISE = 0.02

# ---------------------------------------------------------------- quantizer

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

@torch.no_grad()
def main(argv=None):
    args = parse_args(argv, __doc__)
    bench = Bench(args)
    layers = bench.layers

    ranges, report = {}, {}
    for name, o in bench.observe().items():
        sample = torch.cat(o.rows).cuda()
        power = sample.square().mean().clamp_min(1e-12)
        report[name] = {"max_over_rms": (torch.maximum(o.hi.max(), -o.lo.min()) / power.sqrt()).item()}
        for bits in (8, 4):
            for per_channel in (False, True):
                lo, hi, err = best_range(sample, o.lo, o.hi, bits, per_channel)
                ranges[name, bits, per_channel] = lo, hi
                report[name][f"noise_a{bits}_{'c' if per_channel else 't'}"] = (err.mean() / power).item()
        o.rows.clear()
    print(f"ranges of {len(layers)} layers fixed on {len(bench.calib)} images, {time.time() - bench.start:.0f} s", flush=True)

    results = {}
    for name, (scope, bits, per_channel) in configurations().items():
        chosen = chosen_layers(scope, layers, bench.binary)
        handles = [layers[n].register_forward_pre_hook(
            Quantizer(is_conv(layers[n]), *ranges[n, bits, per_channel], bits)) for n in chosen]
        results[name] = {"layers": len(chosen), **bench.evaluate()}
        for h in handles:
            h.remove()
        print(name, json.dumps(results[name]), flush=True)

    rules = verdict(results, bench.base, bench.zero_shot)
    print(json.dumps(rules), flush=True)
    bench.save(args.out, results=results, rules=rules, layers=report)

if __name__ == "__main__":
    main()
