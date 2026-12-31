"""
Cost per image of one model from the runs of cluster/measure_cost.sh, written as metrics/Costo/results_<model>.json in
the format of the other results (the dashboard shows Costo as one more dataset).

  params_m  millions of parameters of the modules that run at inference (data_tools/cost_hook)
  gflops    GFLOPs for one image (matrix products, convolutions, attention), all steps and networks included
  mem_gb    peak GPU memory allocated by PyTorch over the timed run (GB, 1e9 bytes)
  sec       seconds per image: (time of the run on N images - time on 1 image) / (N - 1), so loading the models
            and the first-image warm-up cancel out

The low-bit methods (ours, PassionSR, BiMaCoSR) simulate their quantization in floating point on GPU: their memory and
time are those of the simulation, not of a low-bit kernel.

  python data_tools/cost_summary.py <model> --count <count.jsonl> --one <one.jsonl> --many <many.jsonl> \
      --t_one <s> --t_many <s> --n_many <N>
"""

import argparse
import json
import os


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(count, many, t_one, t_many, n_many):
    """count, many: records of the count run and of the run on n_many images -> [[metric, value], ...]"""
    params = max((r.get("params", 0) for r in count), default=0)
    flops = max((r["flops"] for r in count if "flops" in r), default=None)   # None: counted without FLOPs
    peak = max((r.get("peak_bytes", 0) for r in many), default=0)
    row = [["params_m", params / 1e6], ["gflops", (flops or 0) / 1e9], ["mem_gb", peak / 1e9],
           ["sec", (t_many - t_one) / (n_many - 1)]]
    return [r for r in row if not (r[0] == "gflops" and flops is None)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--count", required=True)
    p.add_argument("--many", required=True)
    p.add_argument("--t_one", type=float, required=True)
    p.add_argument("--t_many", type=float, required=True)
    p.add_argument("--n_many", type=int, required=True)
    p.add_argument("--out_dir", default="metrics/Costo")
    args = p.parse_args(argv)
    row = summarize(read(args.count), read(args.many), args.t_one, args.t_many, args.n_many)
    gpus = {r["gpu"] for r in read(args.many) if "gpu" in r}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"results_{args.model}.json"), "w") as f:
        json.dump({"Costo": row}, f, indent=1)
    print(f"{args.model}: " + ", ".join(f"{k} {v:.3g}" for k, v in row) + f" ({', '.join(sorted(gpus)) or 'no GPU'})")


if __name__ == "__main__":
    main()
