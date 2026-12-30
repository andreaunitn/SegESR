import numpy as np
from PIL import Image

from data_tools.reliability_targets import highpass, luminance, window_stats, windows

def _detail(seed, size=64):
    return highpass(np.random.default_rng(seed).normal(size=(size, size)), 1 / 8)

def test_same_detail_is_reliable_whatever_the_low_frequencies():
    gt = _detail(0)
    t = np.arange(64) / 64
    smooth = 0.5 + 0.3 * np.add.outer(np.cos(2 * np.pi * t), np.sin(4 * np.pi * t))   # periodic, low frequencies only
    rho, e_sr, e_gt = window_stats(gt + smooth, gt, window=16)
    assert rho.shape == (4, 4) and np.all(rho > 0.99)
    assert np.allclose(e_sr, e_gt, rtol=1e-3)

def test_invented_detail_has_low_correlation():
    rho, _, _ = window_stats(_detail(1), _detail(2), window=16)
    assert abs(rho.mean()) < 0.1

def test_opposite_detail_and_no_detail():
    gt = _detail(3)
    rho, _, _ = window_stats(-gt, gt, window=16)
    assert np.all(rho < -0.99)
    flat = np.full((64, 64), 0.5)
    rho, e_sr, _ = window_stats(flat, gt, window=16)
    assert np.all(np.abs(rho) < 1e-3) and np.all(e_sr < 1e-12)

def test_windows_layout():
    a = np.arange(8 * 8).reshape(8, 8)
    w = windows(a, 4)
    assert w.shape == (2, 2, 16)
    assert list(w[0, 1, :4]) == [4, 5, 6, 7] and w[1, 0, 0] == 32

def test_luminance(tmp_path):
    Image.fromarray(np.full((4, 4, 3), (255, 0, 0), dtype=np.uint8)).save(tmp_path / "r.png")
    assert np.allclose(luminance(tmp_path / "r.png"), 0.299)
