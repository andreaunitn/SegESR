import torch
import torch.nn as nn

from binary.quick_tests import act_quant as aq
from segesr import quant_calib as qc
from segesr.lowbit import fake_quant


def test_fake_quant_grid_zero_and_clipping():
    x = torch.linspace(-1, 3, 1001)
    q = fake_quant(x, torch.tensor(-1.0), torch.tensor(3.0), 4)
    assert len(q.unique()) == 16
    assert (q - x).abs().max() <= 4 / 15 * 1.01   # the zero point is rounded: one end can be clipped by half a step
    assert fake_quant(torch.zeros(1), torch.tensor(-0.7), torch.tensor(3.0), 4).item() == 0
    assert fake_quant(torch.tensor([50.0]), torch.tensor(0.0), torch.tensor(3.0), 8).item() == 3


def test_best_range_clips_outliers_and_channels_help():
    torch.manual_seed(0)
    x = torch.randn(4096, 8)
    x[:, 0] *= 50   # one channel with large values
    lo, hi = x.amin(0).clamp_max(0), x.amax(0).clamp_min(0)
    t = qc.best_range(x, lo, hi, 4, per_channel=False)
    c = qc.best_range(x, lo, hi, 4, per_channel=True)
    assert t[0].dim() == 0 and c[0].shape == (8,)
    full = (fake_quant(x, lo.min(), hi.max(), 4) - x).square().mean()
    assert t[2] <= full
    assert c[2][1:].mean() < 0.05 * t[2]   # seen per channel, the normal ones keep their resolution


def test_best_range_constant_and_one_sided_channels():
    x = torch.stack([torch.full((64,), 2.0), torch.full((64,), -2.0), torch.zeros(64)], 1)
    lo, hi = x.amin(0).clamp_max(0), x.amax(0).clamp_min(0)
    r = qc.best_range(x, lo, hi, 4, per_channel=True)
    assert torch.allclose(fake_quant(x, r[0], r[1], 4), x, atol=1e-5)


def test_observer_then_quantizer_on_conv_and_linear():
    torch.manual_seed(0)
    for layer, x in ((nn.Conv2d(6, 4, 3, padding=1), torch.randn(2, 6, 16, 16)), (nn.Linear(6, 4), torch.randn(2, 50, 6))):
        ref = layer(x)
        obs = qc.Observer(qc.is_conv(layer), 10000)
        h = layer.register_forward_pre_hook(obs)
        layer(x)
        h.remove()
        sample = torch.cat(obs.rows)
        assert sample.shape[1] == 6
        errors = {}
        for bits in (8, 4):
            for per_channel in (False, True):
                lo, hi, _ = qc.best_range(sample, obs.lo, obs.hi, bits, per_channel)
                h = layer.register_forward_pre_hook(qc.Quantizer(qc.is_conv(layer), lo, hi, bits))
                errors[bits, per_channel] = (layer(x) - ref).square().mean()
                h.remove()
        assert 0 < errors[8, False] < errors[4, False] and errors[8, True] < errors[4, True]
        assert torch.equal(layer(x), ref)   # the hooks are gone


def test_configurations_and_layers():
    names = ["down_blocks.0.resnets.0.conv1", "mid_block.attentions.0.transformer_blocks.0.attn1.to_q"]
    cfg = aq.configurations()
    assert cfg["bin-a8-t"] == ("bin", 8, False) and cfg["all-a4-c"] == ("all", 4, True) and len(cfg) == 21
    assert aq.chosen_layers("all", names, {names[1]}) == names
    assert aq.chosen_layers("bin", names, {names[1]}) == names[1:]
    assert aq.chosen_layers("down0", names, set()) == names[:1] and aq.chosen_layers("attn1", names, set()) == names[1:]


def test_verdict():
    r = {"bin-a8-t": {"lpips_fp": 0.10}, "bin-a4-t": {"lpips_fp": 0.30}}
    v = aq.verdict(r, {"lpips_fp": 0.083}, {"lpips_fp": 0.266})
    assert v["a8_pass"] and not v["a4_worth_training"]
