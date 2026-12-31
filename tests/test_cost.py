"""data_tools/cost_hook (startup probe) and data_tools/cost_summary.py."""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data_tools.cost_summary import count_metrics, main, summarize

SCRIPT = """
import torch
import torch.nn.functional as F

class Quantizer:
    quant_bits = 8

class Plain(torch.nn.Module):   # weights as plain tensor attributes, as the quantized layers of PassionSR
    def __init__(self):
        super().__init__()
        self.weight = torch.ones(5, 2)
        self.org_weight = self.weight.clone()   # kept, never read: not counted
        self.weight_quantizer_0, self.use_weight_quant = Quantizer(), True   # 8-bit weights, as PassionSR
    def forward(self, x):
        return F.linear(x, self.weight)

class BinaryLinear(torch.nn.Linear):   # 1-bit weights, as BiMaCoSR
    pass

net = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Linear(4, 2), Plain(), BinaryLinear(5, 3))
net[0].cost_weight_bits = 1   # as our layers after segesr/binary.py load_packed
unused = torch.nn.Linear(100, 100)   # loaded, never run: not counted
with torch.no_grad():
    net(torch.zeros(3, 8))
    net(torch.zeros(3, 8))           # a module run twice counts its weights once
"""
WEIGHTS = 8 * 4 + 4 + 4 * 2 + 2 + 5 * 2 + 5 * 3 + 3
# Quantized weights at their bits plus one fp16 scale per output channel, everything else (biases included) fp16
BITS = (8 * 4 * 1 + 4 * 16) + 4 * 16 + (4 * 2 + 2) * 16 + (5 * 2 * 8 + 5 * 16) + (5 * 3 * 1 + 3 * 16) + 3 * 16


def run(tmp_path, **env):
    out = tmp_path / "cost.jsonl"
    full = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "data_tools", "cost_hook"), COST_OUT=str(out), **env)
    subprocess.run([sys.executable, "-c", SCRIPT], env=full, check=True)
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_hook_counts_parameters_and_flops(tmp_path):
    (record,) = run(tmp_path, COST_COUNT="1")
    assert record["params"] == WEIGHTS and record["weight_bits_all"] == BITS
    assert record["flops"] == 2 * 2 * 3 * (8 * 4 + 4 * 2 + 2 * 5 + 5 * 3)   # 2 passes, 2 FLOPs per multiply-add, batch 3


def test_hook_without_flops_and_timed(tmp_path):
    (record,) = run(tmp_path, COST_COUNT="1", COST_NOFLOPS="1")
    assert record["params"] == WEIGHTS and "flops" not in record
    (tmp_path / "timed").mkdir()
    (timed,) = run(tmp_path / "timed")
    assert "params" not in timed and "flops" not in timed and "weight_bits_all" not in timed


TEXT_SCRIPT = """
import sys
import torch

class CLIPTextModel(torch.nn.Module):   # a text encoder (matched by its class name)
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 4)
    def forward(self, ids):
        return self.embed(ids).mean(1)

torch.manual_seed(0)   # the same weights in every run, as loaded from a checkpoint
text, unet = CLIPTextModel(), torch.nn.Linear(4, 4)
with torch.no_grad():
    unet(torch.zeros(1, 4))   # run once at setup, as the dummy forward pass of PassionSR
    for image in range(int(sys.argv[2])):
        ids = torch.tensor([[1, 2]]) if sys.argv[1] == "fixed" else torch.tensor([[1, image]])
        unet(text(ids))
"""
UNET_BITS, TEXT_BITS = (4 * 4 + 4) * 16, 10 * 4 * 16
UNET_FLOPS = 2 * 4 * 4   # one image, batch 1


def run_text(tmp_path, prompt, images):
    out = tmp_path / f"{prompt}{images}.jsonl"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "data_tools", "cost_hook"), COST_OUT=str(out), COST_COUNT="1")
    subprocess.run([sys.executable, "-c", TEXT_SCRIPT, prompt, str(images)], env=env, check=True)
    return [json.loads(out.read_text())]


def test_fixed_prompt_text_encoder_left_out_of_storage(tmp_path):
    for prompt, bits in (("fixed", UNET_BITS), ("per_image", UNET_BITS + TEXT_BITS)):
        two, one = run_text(tmp_path, prompt, 2), run_text(tmp_path, prompt, 1)
        (encoder,) = two[0]["text_encoders"]
        assert encoder["class"] == "CLIPTextModel" and encoder["params"] == 40 and encoder["bits"] == TEXT_BITS
        assert len(encoder["signatures"]) == (1 if prompt == "fixed" else 2)
        row = dict(count_metrics(two, one))
        assert row["params_m"] == (4 * 4 + 4 + 10 * 4) / 1e6   # parameters keep the encoder
        assert row["weights_mb"] == bits / 8 / 1e6
        assert row["gflops"] == UNET_FLOPS / 1e9   # the setup pass cancels out
        # without the run on one image nothing cancels out
        assert dict(count_metrics(two))["weights_mb"] == (UNET_BITS + TEXT_BITS) / 8 / 1e6
        assert dict(count_metrics(two))["gflops"] == 3 * UNET_FLOPS / 1e9


def test_summarize():
    row = dict(summarize([{"params": 2e6, "flops": 3e9, "weight_bits_all": 8e6}, {"params": 0}],
                         [{"peak_bytes": 5e9}, {"peak_bytes": 1e9}], t_one=10.0, t_many=30.0, n_many=11))
    assert row == {"params_m": 2.0, "weights_mb": 1.0, "gflops": 3.0, "mem_gb": 5.0, "sec": 2.0}
    assert "gflops" not in dict(summarize([{"params": 1e6}], [], 1.0, 2.0, 2))
    one = [{"params": 1e6, "flops": 3e9}]
    assert dict(summarize([{"params": 1e6, "flops": 5e9}], [], 1.0, 2.0, 2, count_one=one))["gflops"] == 2.0


def test_count_only_keeps_memory_and_time(tmp_path):
    (tmp_path / "results_m.json").write_text(json.dumps(
        {"Costo": [["params_m", 9.0], ["gflops", 9.0], ["mem_gb", 5.0], ["sec", 2.0]]}))
    (tmp_path / "count.jsonl").write_text(json.dumps({"params": 2e6, "weight_bits_all": 8e6}) + "\n")
    main(["m", "--count", str(tmp_path / "count.jsonl"), "--count_only", "--out_dir", str(tmp_path)])
    row = dict(json.loads((tmp_path / "results_m.json").read_text())["Costo"])
    # no FLOPs in the new count: the old ones are dropped, not kept from another count
    assert row == {"params_m": 2.0, "weights_mb": 1.0, "mem_gb": 5.0, "sec": 2.0}
