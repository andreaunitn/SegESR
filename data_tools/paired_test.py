"""
Paired comparison of two models, image by image, on the per-image metrics of data_tools/metrics.py
(perimage_results_<name>.json) and data_tools/seg_hallucination.py (perimage_seghall_<name>.json).

For every metric: mean difference B - A, its 95% confidence interval and two-sided p-value (paired t, normal
approximation: fine for the ~100+ images of the test sets), and on how many images B is better. Differences are
oriented so that a positive "better" count favours B whatever the direction of the metric.

Usage (standard library only):
    python3 data_tools/paired_test.py freqortho freqortho_sam_mask_coarse_noimage
    python3 data_tools/paired_test.py freqortho freqortho_sam_full_noimage --prefix perimage_seghall --datasets RealSR
"""

import argparse
import json
import math
import os

LOWER_IS_BETTER = {"lpips", "dists", "niqe", "lost_area", "invented_area"}

def compare(a, b):
    """{metric: stats} of B against A, matched by image name; NaN values are skipped."""

    b_by_image = {row["image"]: row for row in b}
    pairs = [(row, b_by_image[row["image"]]) for row in a if row["image"] in b_by_image]
    stats = {}
    for key in [k for k in a[0] if k != "image"]:
        diffs = [y[key] - x[key] for x, y in pairs if key in y and not (math.isnan(x[key]) or math.isnan(y[key]))]
        n = len(diffs)
        if n < 2:
            continue
        mean = sum(diffs) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
        se = sd / math.sqrt(n)
        z = mean / se if se > 0 else 0.0
        sign = -1 if key in LOWER_IS_BETTER else 1
        stats[key] = {"n": n, "mean_diff": mean, "ci95": (mean - 1.96 * se, mean + 1.96 * se),
                      "p": math.erfc(abs(z) / math.sqrt(2)),
                      "b_better": sum(1 for d in diffs if sign * d > 0), "a_better": sum(1 for d in diffs if sign * d < 0)}
    return stats

def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired per-image comparison of two models.")
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--prefix", default="perimage_results")
    parser.add_argument("--datasets", nargs="+", default=["RealSR", "DRealSR", "DIV2K", "RealLR200"])
    parser.add_argument("--metrics_dir", default="metrics")
    args = parser.parse_args(argv)
    for dataset in args.datasets:
        paths = [os.path.join(args.metrics_dir, dataset, f"{args.prefix}_{name}.json") for name in (args.a, args.b)]
        if not all(os.path.exists(p) for p in paths):
            print(f"== {dataset}: missing {', '.join(p for p in paths if not os.path.exists(p))}")
            continue
        a, b = (json.load(open(p)) for p in paths)
        print(f"== {dataset}: {args.b} - {args.a}")
        print(f"{'metric':<15}{'n':>6}{'mean diff':>12}{'95% CI':>24}{'p':>9}  B better / A better")
        for key, s in compare(a, b).items():
            ci = f"[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]"
            mark = " *" if s["p"] < 0.05 else ""
            print(f"{key:<15}{s['n']:>6}{s['mean_diff']:>+12.4f}{ci:>24}{s['p']:>9.3f}  {s['b_better']} / {s['a_better']}{mark}")

if __name__ == "__main__":
    main()
