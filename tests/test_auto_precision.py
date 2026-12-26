"""Automatic mixed precision (binary/auto_precision.py, train.py --keep_layers): the knapsack is exact, the plans respect
the budget, a plan file reaches the selector of train.py, and old configs resume without --keep_layers."""

import itertools
import json
import random

import pytest

import train
from binary import auto_precision as ap
from segesr.binary import selector


def brute_force(sizes, values, budget, unit):
    w = [max(1, -(-s // unit)) for s in sizes]
    best = 0.0
    for r in range(len(sizes) + 1):
        for keep in itertools.combinations(range(len(sizes)), r):
            if sum(w[i] for i in keep) <= budget // unit:
                best = max(best, sum(values[i] for i in keep))
    return best


@pytest.mark.parametrize("seed", range(20))
def test_knapsack_is_optimal_and_within_budget(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 9)
    sizes = [rng.randint(1, 40) * 1000 for _ in range(n)]
    values = [rng.random() for _ in range(n)]
    budget, unit = rng.randint(0, 150) * 1000, 1000
    keep = ap.knapsack(sizes, values, budget, unit=unit)
    assert sum(sizes[i] for i in keep) <= budget
    assert sum(values[i] for i in keep) == pytest.approx(brute_force(sizes, values, budget, unit))


def test_knapsack_rounds_sizes_up_so_the_budget_holds():
    assert len(ap.knapsack([1500, 1500], [1.0, 1.0], 3000, unit=1000)) == 1   # 2 units each, 3 units of budget: one only
    assert len(ap.knapsack([1500, 1500], [1.0, 1.0], 4000, unit=1000)) == 2


def probe():
    layers = {f"down_blocks.0.resnets.{i}.conv1": {"params": (i + 1) * 100_000, "mse": v}
              for i, v in enumerate([0.5, 0.1, 0.9, 0.05])}
    return {"layers": layers, "groups": {"down0": {"params": 1_000_000, "mse": 2.0}}, "mix_hr_params": 1_000_000}


def test_plans_respect_the_budget_and_prefer_damage_per_parameter():
    p = probe()
    keep = ap.plan_layers(p, 400_000)
    assert sum(p["layers"][n]["params"] for n in keep) <= 400_000
    assert set(keep) == {"down_blocks.0.resnets.0.conv1", "down_blocks.0.resnets.2.conv1"}   # 0.5 + 0.9 in 400k
    assert ap.predicted_mse(p, keep) == pytest.approx(0.15)
    rnd = ap.random_layers(p, 400_000)
    assert sum(p["layers"][n]["params"] for n in rnd) <= 400_000
    assert ap.plan_groups(p, 999_999) == [] and ap.plan_groups(p, 1_000_000) == ["down0"]


def test_plan_file_reaches_the_selector_of_train(tmp_path):
    p = probe()
    path = tmp_path / "plan.json"
    ap.write_plan(path, "freqortho", ["down_blocks.0.resnets.2.conv1"], 400_000, p, "test")
    keep = train.load_plan(path, "freqortho")
    assert keep == ap.load_plan(path) == ["down_blocks.0.resnets.2.conv1"]
    select = selector(keep_layers=keep)
    assert not select("down_blocks.0.resnets.2.conv1") and select("down_blocks.0.resnets.1.conv1")
    with pytest.raises(SystemExit):
        train.load_plan(path, "osediff")


def test_train_args_and_resume_of_old_configs(tmp_path):
    args = train.parse_args(["--output_dir", str(tmp_path), "--keep_layers", "plan.json"])
    assert args.keep_layers == "plan.json" and "keep_layers" in train.FIXED_ARGS
    with pytest.raises(SystemExit):
        train.parse_args(["--output_dir", str(tmp_path), "--keep_layers", "plan.json", "--lowbit", "x.pt"])
    old = {k: getattr(train.parse_args(["--output_dir", str(tmp_path)]), k) for k in train.FIXED_ARGS}
    del old["keep_layers"]   # a run started before --keep_layers
    (tmp_path / "config.json").write_text(json.dumps(old))
    train.check_config(tmp_path, train.parse_args(["--output_dir", str(tmp_path)]))   # resumes: no SystemExit
    with pytest.raises(SystemExit):
        train.check_config(tmp_path, args)


def test_spearman():
    assert ap.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert ap.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_unit_of_names_the_block_of_a_layer():
    assert ap.unit_of("down_blocks.0.attentions.1.transformer_blocks.0.attn1.to_q") == "down_blocks.0.attentions.1"
    assert ap.unit_of("up_blocks.2.upsamplers.0.conv") == "up_blocks.2.upsamplers.0"
    assert ap.unit_of("mid_block.resnets.1.conv2.base_layer") == "mid_block.resnets.1"


def test_plan_groups_is_exact_where_rounding_failed():
    # the four groups fill the budget to the parameter: rounded to 50 000 they missed it in the first test
    groups = {"a": (10_800_001, 4.0), "b": (37_400_001, 3.0), "c": (19_300_001, 3.0), "d": (72_299_997, 2.0),
              "e": (62_300_000, 0.1)}
    p = {"groups": {g: {"params": s, "mse": v} for g, (s, v) in groups.items()}}
    assert sorted(ap.plan_groups(p, 139_800_000)) == ["a", "b", "c", "d"]


def test_greedy_sees_interactions_that_the_sum_misses():
    # a and b only help together (each alone does nothing); c helps alone a little
    sizes = {"a": 1, "b": 1, "c": 2}
    def measure(kept):
        k = set(kept)
        return 10.0 - (6.0 if {"a", "b"} <= k else 0.0) - (0.8 if "c" in k else 0.0) - (0.5 if k & {"a", "b"} else 0.0)
    path = ap.greedy_path(list(sizes), sizes, measure, budget=2, log=lambda m: None)
    assert [p["unit"] for p in path] == [None, "a", "b"]
    assert path[-1]["mse"] == pytest.approx(3.5) and path[-1]["kept_params"] == 2
    assert ap.path_prefix(path, 1) == ["a"] and ap.path_prefix(path, 0) == []


def test_greedy_stops_when_nothing_lowers_the_error():
    path = ap.greedy_path(["a", "b"], {"a": 1, "b": 1}, lambda kept: 1.0, budget=10, log=lambda m: None)
    assert path == [{"unit": None, "kept_params": 0, "mse": 1.0}]

def test_report_reads_the_lpips_greedy(tmp_path, capsys):
    def config(lpips):
        return {"kept_params_m": 1.0, "kept_layers": 1, "lpips_fp": lpips, "psnr_fp": 30.0, "predicted_mse": 1.0,
                "calib_mse": 1.0}
    for base, d in zip(ap.BASES, (-0.03, 0.0)):
        configs = {"mix_hr": config(0.3), "groups_100": config(0.3),
                   **{f"greedy_{round(f * 100)}": config(0.3 + d) for f in ap.FRACTIONS}}
        (tmp_path / f"check_greedy_lpips_{base}.json").write_text(
            json.dumps({"b0_params": 1e6, "groups_100_kept": ["down0"], "configs": configs}))
    ap.main(["report", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "greedy plan, LPIPS criterion" in out and "rule: PASSED" in out
