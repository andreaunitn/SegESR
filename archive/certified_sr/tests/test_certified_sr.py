import numpy as np
import torch

from certified_sr import composite, gain, gaussian_blur, highpass_t, window_rho
from data_tools.reliability_targets import highpass, window_stats

def test_torch_window_stats_match_numpy():
    rng = np.random.default_rng(0)
    sr, gt = rng.random((64, 80)), rng.random((64, 80))
    sr = 0.5 * sr + 0.5 * gt
    rho, e_sr, _ = window_stats(sr, gt)
    rho_t, e_t = window_rho(highpass_t(torch.from_numpy(sr)), highpass_t(torch.from_numpy(gt)))
    assert np.allclose(rho_t.numpy(), rho, atol=1e-5)
    assert np.allclose(e_t.numpy(), e_sr, rtol=1e-4)
    assert np.allclose(highpass_t(torch.from_numpy(sr)).numpy(), highpass(sr, 1 / 8))

def test_composite_endpoints_and_constant_blur():
    sr, fb = torch.rand(3, 48, 64, dtype=torch.float64), torch.rand(3, 48, 64, dtype=torch.float64)
    assert torch.allclose(composite(sr, fb, torch.ones(3, 4, dtype=torch.bool)), sr)
    assert torch.allclose(composite(sr, fb, torch.zeros(3, 4, dtype=torch.bool)), fb)
    assert torch.allclose(gaussian_blur(torch.full((1, 1, 20, 30), 0.7, dtype=torch.float64), 4.0),
                          torch.full((1, 1, 20, 30), 0.7, dtype=torch.float64))
    keep = torch.zeros(3, 4, dtype=torch.bool)
    keep[1, 1] = True
    out = composite(sr, fb, keep, feather=0)
    assert torch.equal(out[:, 16:32, 16:32], sr[:, 16:32, 16:32]) and torch.equal(out[:, :16], fb[:, :16])

def test_gain_interpolates_the_blend_curve():
    res = {"certified": {"s": {"f": {"alpha 0.1": {"invented": 0.2, "lpips": 0.25}}}},
           "blend": {"f": {"lambda 0.0": {"invented": 0.1, "lpips": 0.4}, "lambda 1.0": {"invented": 0.3, "lpips": 0.2}}}}
    g, inv = gain(res, "s", "f", 0.1)
    assert inv == 0.2 and abs(g - (0.3 - 0.25)) < 1e-12
