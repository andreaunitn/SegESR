import torch
import torch.nn.functional as F

from binary.quick_tests import ideas
from segesr import lowbit as lb
from segesr import quant_calib as qc
from segesr.binary import alpha_of, signs


def test_sparse_lowrank_branches():
    torch.manual_seed(0)
    w = torch.randn(64, 32, 3, 3)
    approx, size = ideas.sparse_lowrank(w, 0, 0)
    assert torch.allclose(approx, alpha_of(w) * signs(w)) and size == w.numel() / 8 + 2 * 64
    errors = [((ideas.sparse_lowrank(w, p, r)[0] - w).square().sum() / w.square().sum()).item()
              for p, r in [(0, 0), (2, 0), (2, 16)]]
    assert errors[0] > errors[1] > errors[2]
    _, size = ideas.sparse_lowrank(w, 2, 16)
    k = round(0.02 * w.numel())
    assert size == w.numel() / 8 + 2 * 64 + 6 * k + 2 * 16 * (64 + 32 * 9)


def test_rot_quantizer_is_what_an_integer_kernel_computes():
    torch.manual_seed(0)
    w, x = torch.randn(16, 64, 3, 3), torch.randn(2, 64, 8, 8)
    x[:, :2] *= 30
    sample = x.movedim(1, -1).reshape(-1, 64)
    R = lb.rotation(64, 0)
    _, _, w_eff, (s, _, lo, hi, bits) = qc.plan(w, sample, 4, 4, R, qc.STRENGTHS)
    simulated = F.conv2d(qc.RotQuantizer(True, s, R, lo, hi, bits)(None, (x,))[0], w_eff, padding=1)
    codes = lb.fake_quant(lb.rotate(x / s.reshape(1, -1, 1, 1), R, 1), lo, hi, bits)
    integer = F.conv2d(codes, lb.quant_weight(lb.rotate(w * s.reshape(1, -1, 1, 1), R, 1), 4), padding=1)
    assert torch.allclose(simulated, integer, atol=1e-3)


def test_rot_configurations():
    assert ideas.ROT["w4a4-srot-binrot"] == (4, 4, "srot", "binrot")
    assert ideas.ROT["w8a4"] == (8, 4, "smooth", "plain")
