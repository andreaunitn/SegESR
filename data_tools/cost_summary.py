"""
Cost per image of one model from the runs of cluster/measure_cost.sh, written as metrics/Costo/results_<model>.json in
the format of the other results (the dashboard shows Costo as one more dataset).

  params_m  millions of parameters of the modules that run at inference (data_tools/cost_hook)
  weights_mb  storage of those weights in MB (1e6 bytes) at the precision of the method once deployed: quantized
            layers at their bits (plus one fp16 scale per output channel), everything else fp16; a text encoder
            with a fixed prompt (a second image leaves its outputs unchanged) left out, its output being a stored
            constant
  gflops    GFLOPs for one image (matrix products, convolutions, attention), all steps and networks included:
            FLOPs of the count run on two images - FLOPs of the run on one, so that what a script runs once (e.g.
            the dummy forward pass with which PassionSR sets its quantizers up) cancels out
  mem_gb    peak GPU memory allocated by PyTorch over the timed run (GB, 1e9 bytes)
  sec       seconds per image: (time of the run on N images - time on 1 image) / (N - 1), so loading the models
            and the first-image warm-up cancel out

The low-bit methods (ours, PassionSR, BiMaCoSR) simulate their quantization in floating point on GPU: their memory and
time are those of the simulation, not of a low-bit kernel.

  python data_tools/cost_summary.py <model> --count <count2.jsonl> --count_one <count1.jsonl> --many <many.jsonl> \
      --t_one <s> --t_many <s> --n_many <N>
  python data_tools/cost_summary.py <model> --count <count2.jsonl> --count_one <count1.jsonl> --count_only
      # new count, memory and time kept
"""

import argparse
import json
import os


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main_record(records):
    """The record of the process that ran the model (the one with the most parameters), {} if none counted."""
    return max((r for r in records if "params" in r), key=lambda r: r["params"], default={})


def encoder_keys(record):
    """Text encoders of a count record by class and order of first call: {(class, index): encoder}."""
    keys, seen = {}, {}
    for e in record.get("text_encoders", []):
        n = seen[e["class"]] = seen.get(e["class"], -1) + 1
        keys[(e["class"], n)] = e
    return keys


def fixed_encoders(two, one):
    """Keys of the text encoders whose outputs on two images are those on one: a fixed prompt."""
    first = encoder_keys(one)
    return {k for k, e in encoder_keys(two).items() if k in first and set(e["signatures"]) == set(first[k]["signatures"])}


def count_metrics(count, count_one=None):
    """Records of the count runs on two images (count) and on one (count_one) -> [[metric, value], ...]: params_m,
    weights_mb (if recorded), gflops per image (if counted). Without count_one nothing cancels out: every text encoder
    counts, and the FLOPs are those of the whole run."""
    two, one = main_record(count), main_record(count_one or [])
    row = [["params_m", two.get("params", 0) / 1e6]]
    if "weight_bits_all" in two:
        encoders = encoder_keys(two)
        bits = two["weight_bits_all"] - sum(encoders[k]["bits"] for k in fixed_encoders(two, one))
        row.append(["weights_mb", bits / 8 / 1e6])
    if "flops" in two:
        flops = two["flops"] - one.get("flops", 0)
        row.append(["gflops", flops / 1e9])
    return row


def summarize(count, many, t_one, t_many, n_many, count_one=None):
    """count, count_one, many: records of the count runs on two images and on one, and of the run on n_many images
    -> [[metric, value], ...]"""
    peak = max((r.get("peak_bytes", 0) for r in many), default=0)
    return count_metrics(count, count_one) + [["mem_gb", peak / 1e9], ["sec", (t_many - t_one) / (n_many - 1)]]


def update_count(old, count, count_one=None):
    """The rows of an earlier result with the count metrics replaced by those of new count runs."""
    new = count_metrics(count, count_one)
    names = {k for k, _ in new}
    return new + [[k, v] for k, v in old if k not in names and k not in COUNT_METRICS]


COUNT_METRICS = ("params_m", "weights_mb", "gflops")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--count", required=True, help="Records of the count run on two images.")
    p.add_argument("--count_one", help="Records of the count run on the first of them alone.")
    p.add_argument("--many")
    p.add_argument("--t_one", type=float)
    p.add_argument("--t_many", type=float)
    p.add_argument("--n_many", type=int)
    p.add_argument("--count_only", action="store_true",
                   help="Replace only the count metrics of the existing result (memory and time kept).")
    p.add_argument("--out_dir", default="metrics/Costo")
    args = p.parse_args(argv)
    count_one = read(args.count_one) if args.count_one else None
    path = os.path.join(args.out_dir, f"results_{args.model}.json")
    if args.count_only:
        old = []
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)["Costo"]
        row, gpus = update_count(old, read(args.count), count_one), {r["gpu"] for r in read(args.count) if "gpu" in r}
    else:
        if None in (args.many, args.t_one, args.t_many, args.n_many):
            p.error("--many, --t_one, --t_many and --n_many are needed without --count_only")
        row = summarize(read(args.count), read(args.many), args.t_one, args.t_many, args.n_many, count_one)
        gpus = {r["gpu"] for r in read(args.many) if "gpu" in r}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"Costo": row}, f, indent=1)
    print(f"{args.model}: " + ", ".join(f"{k} {v:.3g}" for k, v in row) + f" ({', '.join(sorted(gpus)) or 'no GPU'})")


if __name__ == "__main__":
    main()
