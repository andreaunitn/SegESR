"""data_tools/cost_hook (startup probe) and data_tools/cost_summary.py."""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data_tools.cost_summary import summarize

SCRIPT = """
import torch
import torch.nn.functional as F

class Plain(torch.nn.Module):   # weights as plain tensor attributes, as the quantized layers of PassionSR
    def __init__(self):
        super().__init__()
        self.weight = torch.ones(5, 2)
        self.org_weight = self.weight.clone()   # kept, never read: not counted
    def forward(self, x):
        return F.linear(x, self.weight)

net = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Linear(4, 2), Plain())
unused = torch.nn.Linear(100, 100)   # loaded, never run: not counted
with torch.no_grad():
    net(torch.zeros(3, 8))
    net(torch.zeros(3, 8))           # a module run twice counts its weights once
"""
WEIGHTS = 8 * 4 + 4 + 4 * 2 + 2 + 5 * 2


def run(tmp_path, **env):
    out = tmp_path / "cost.jsonl"
    full = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "data_tools", "cost_hook"), COST_OUT=str(out), **env)
    subprocess.run([sys.executable, "-c", SCRIPT], env=full, check=True)
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_hook_counts_parameters_and_flops(tmp_path):
    (record,) = run(tmp_path, COST_COUNT="1")
    assert record["params"] == WEIGHTS
    assert record["flops"] == 2 * 2 * 3 * (8 * 4 + 4 * 2 + 2 * 5)   # 2 passes, 2 FLOPs per multiply-add, batch 3


def test_hook_without_flops_and_timed(tmp_path):
    (record,) = run(tmp_path, COST_COUNT="1", COST_NOFLOPS="1")
    assert record["params"] == WEIGHTS and "flops" not in record
    (tmp_path / "timed").mkdir()
    (timed,) = run(tmp_path / "timed")
    assert "params" not in timed and "flops" not in timed


def test_summarize():
    row = dict(summarize([{"params": 2e6, "flops": 3e9}, {"params": 0}], [{"peak_bytes": 5e9}, {"peak_bytes": 1e9}],
                         t_one=10.0, t_many=30.0, n_many=11))
    assert row == {"params_m": 2.0, "gflops": 3.0, "mem_gb": 5.0, "sec": 2.0}
    assert "gflops" not in dict(summarize([{"params": 1e6}], [], 1.0, 2.0, 2))
