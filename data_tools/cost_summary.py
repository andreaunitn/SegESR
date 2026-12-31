"""
Cost per image of one model from the runs of cluster/measure_cost.sh, written as metrics/Costo/results_<model>.json in
the format of the other results (the dashboard shows Costo as one more dataset).

  params_m  millions of parameters of the modules that run at inference (data_tools/cost_hook)
  weights_mb  storage of those weights in MB (1e6 bytes) at the precision of the method once deployed: quantized
            layers at their bits (plus one fp16 scale per output channel), everything else fp16; a text encoder
            with a fixed prompt (the same input for every image) left out, its output being a stored constant
  gflops    GFLOPs for one image (matrix products, convolutions, attention), all steps and networks included
  mem_gb    peak GPU memory allocated by PyTorch over the timed run (GB, 1e9 bytes)
  sec       seconds per image: (time of the run on N images - time on 1 image) / (N - 1), so loading the models
            and the first-image warm-up cancel out

The low-bit methods (ours, PassionSR, BiMaCoSR) simulate their quantization in floating point on GPU: their memory and
time are those of the simulation, not of a low-bit kernel.

  python data_tools/cost_summary.py <model> --count <count.jsonl> --count_images 2 --many <many.jsonl> \
      --t_one <s> --t_many <s> --n_many <N>
  python data_tools/cost_summary.py <model> --count <count.jsonl> --count_only   # new count, memory and time kept
"""

import argparse
import json
import os


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def count_metrics(count, images=1):
    """Records of the count run on `images` images -> [[metric, value], ...]: params_m, weights_mb (if recorded),
    gflops per image (if counted)."""
    params = max((r.get("params", 0) for r in count), default=0)
    bits = max((r["weight_bits"] for r in count if "weight_bits" in r), default=None)
    flops = max((r["flops"] for r in count if "flops" in r), default=None)   # None: counted without FLOPs
    row = [["params_m", params / 1e6]]
    if bits is not None:
        row.append(["weights_mb", bits / 8 / 1e6])
    if flops is not None:
        row.append(["gflops", flops / images / 1e9])
    return row


def summarize(count, many, t_one, t_many, n_many, count_images=1):
    """count, many: records of the count run (on count_images images) and of the run on n_many images
    -> [[metric, value], ...]"""
    peak = max((r.get("peak_bytes", 0) for r in many), default=0)
    return count_metrics(count, count_images) + [["mem_gb", peak / 1e9], ["sec", (t_many - t_one) / (n_many - 1)]]


def update_count(old, count, images=1):
    """The rows of an earlier result with the count metrics replaced by those of a new count run."""
    new = count_metrics(count, images)
    names = {k for k, _ in new}
    return new + [[k, v] for k, v in old if k not in names and k not in COUNT_METRICS]


COUNT_METRICS = ("params_m", "weights_mb", "gflops")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--count", required=True)
    p.add_argument("--many")
    p.add_argument("--t_one", type=float)
    p.add_argument("--t_many", type=float)
    p.add_argument("--n_many", type=int)
    p.add_argument("--count_images", type=int, default=1, help="Images of the count run (the FLOPs are divided by it).")
    p.add_argument("--count_only", action="store_true",
                   help="Replace only the count metrics of the existing result (memory and time kept).")
    p.add_argument("--out_dir", default="metrics/Costo")
    args = p.parse_args(argv)
    path = os.path.join(args.out_dir, f"results_{args.model}.json")
    if args.count_only:
        old = []
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)["Costo"]
        row, gpus = update_count(old, read(args.count), args.count_images), {r["gpu"] for r in read(args.count) if "gpu" in r}
    else:
        if None in (args.many, args.t_one, args.t_many, args.n_many):
            p.error("--many, --t_one, --t_many and --n_many are needed without --count_only")
        row = summarize(read(args.count), read(args.many), args.t_one, args.t_many, args.n_many, args.count_images)
        gpus = {r["gpu"] for r in read(args.many) if "gpu" in r}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"Costo": row}, f, indent=1)
    print(f"{args.model}: " + ", ".join(f"{k} {v:.3g}" for k, v in row) + f" ({', '.join(sorted(gpus)) or 'no GPU'})")


if __name__ == "__main__":
    main()
