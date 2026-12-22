import torch
import torch.nn as nn

from binary.quick_tests import hr_quant as hq
from segesr import quant_calib as qc
from segesr import lowbit as lb


def outliers(n=2048, c=16):
    x = torch.randn(n, c)
    x[:, 0] *= 60   # one channel with large values
    return x


def test_quant_weight_levels_and_error():
    torch.manual_seed(0)
    for w in (torch.randn(8, 32), torch.randn(8, 16, 3, 3)):
        q4, q8 = lb.quant_weight(w, 4), lb.quant_weight(w, 8)
        assert q4.shape == w.shape and all(len(r.unique()) <= 15 for r in q4.flatten(1))
        assert (q8 - w).square().mean() < (q4 - w).square().mean() < 0.02
    assert torch.equal(lb.quant_weight(torch.zeros(2, 3), 4), torch.zeros(2, 3))


def test_scaling_is_chosen_with_outliers_and_lowers_the_real_error():
    torch.manual_seed(0)
    x = outliers()
    layer = nn.Linear(16, 32)
    layer.weight.data[:, 0] /= 60   # the weights of such a channel are small in real networks
    w, ref = layer.weight.detach().clone(), layer(x).detach()
    r = qc.InputRanges(x, x.amin(0).clamp_max(0), x.amax(0).clamp_min(0), 4)
    errors = {}
    for plain in (True, False):
        noise, strength, wq = qc.choose(w, r, 4, (0.0,) if plain else qc.STRENGTHS)
        s, lo, hi, _ = r.options[strength]
        h = layer.register_forward_pre_hook(qc.ScaledQuantizer(False, s, lo, hi, 4))
        layer.weight.data.copy_(wq)
        real = ((layer(x) - ref).square().mean() / (ref - layer.bias).square().mean()).item()
        h.remove()
        layer.weight.data.copy_(w)
        assert 0.4 < noise / real < 2.5   # the expected error is close to the measured one
        errors[plain] = real
    assert strength > 0 and errors[False] < 0.3 * errors[True]


def test_folded_scale_is_the_integer_computation():
    """The simulation (x quantized then rescaled, W s quantized then divided by s) equals (W s)_q times (x / s)_q."""
    torch.manual_seed(0)
    x = outliers().t().reshape(1, 16, 32, 64)
    conv = nn.Conv2d(16, 8, 3, padding=1, bias=False)
    flat = x.movedim(1, -1).reshape(-1, 16)
    r = qc.InputRanges(flat, flat.amin(0).clamp_max(0), flat.amax(0).clamp_min(0), 4)
    s, lo, hi, _ = r.options[0.5]
    w = conv.weight.detach().clone()
    folded = lb.quant_weight(w * lb.along_inputs(s, w), 4)
    integer = torch.nn.functional.conv2d(lb.fake_quant(x / s.view(1, -1, 1, 1), lo, hi, 4), folded, padding=1)
    conv.weight.data.copy_(folded / lb.along_inputs(s, w))
    h = conv.register_forward_pre_hook(qc.ScaledQuantizer(True, s, lo, hi, 4))
    assert torch.allclose(conv(x), integer, rtol=1e-4, atol=1e-4)
    h.remove()


def test_dead_and_constant_channels_stay_finite():
    x = torch.stack([torch.zeros(64), torch.full((64,), 3.0), torch.randn(64)], 1)
    r = qc.InputRanges(x, x.amin(0).clamp_max(0), x.amax(0).clamp_min(0), 4)
    noise, _, wq = qc.choose(torch.randn(5, 3), r, 4)
    assert noise == noise and noise < 1 and torch.isfinite(wq).all()


def test_fp16_inputs_and_weights_are_left_alone():
    torch.manual_seed(0)
    x, w = outliers(), torch.randn(4, 16)
    r = qc.InputRanges(x, x.amin(0).clamp_max(0), x.amax(0).clamp_min(0), qc.FP)
    assert qc.choose(w, r, qc.FP)[0] == 0
    assert 0 < qc.choose(w, r, 4)[0] < 0.05


def test_size_and_verdict():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.c = nn.Linear(100, 10, bias=False), nn.Linear(100, 20), nn.Linear(7, 3)
    net = Net()
    layers = {"a": net.a, "b": net.b}
    mb = qc.unet_megabytes(net, layers, {"a"}, {"b"}, 4, 8)
    assert abs(mb * 1e6 - (1000 / 8 + 20 + 2000 / 2 + 40 + 200 + 40 + 48)) < 1e-6
    r = {"hr-w4a4": {"lpips_fp": 9}, **{f"full-{k}": {"lpips_fp": v, "unet_mb": 1} for k, v in
                                        (("x", 0.10), ("y", 0.2), ("z", 0.3))}}
    v = hq.verdict(r, {"lpips_fp": 0.083}, {"lpips_fp": 0.266})
    assert [v[f"full-{k}"]["outcome"] for k in "xyz"] == ["free", "trainable", "dropped"] and len(v) == 3
    assert len(hq.configurations()) == 20
