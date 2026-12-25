import numpy as np

from conformal_reliability import crc_threshold, evaluate

def _images(n, rng, signal=2.0, windows=200):
    """Toy images: rho ~ N(0.3, 0.3); the score v0 ranks windows by rho with Gaussian noise."""
    out = []
    for _ in range(n):
        rho = rng.normal(0.3, 0.3, windows)
        out.append({"rho": rho, "v0": -signal * rho + rng.normal(0, 1, windows)})
    return out

def test_threshold_is_empty_below_the_finite_sample_correction():
    scores = [np.arange(5.0)] * 3
    invented = [np.ones(5)] * 3
    assert crc_threshold(scores, invented, 0.2) == -np.inf     # (0 + 1) / 4 > 0.2
    assert crc_threshold(scores, [np.zeros(5)] * 3, 0.3) == np.inf   # no invented window: trust everything

def test_threshold_keeps_ties_together():
    scores = [np.array([0.0, 1.0, 1.0, 2.0])] * 9
    invented = [np.array([0.0, 0.0, 1.0, 1.0])] * 9
    # Trusting score <= 1 costs 1/4 per image: (9 * 0.25 + 1) / 10 = 0.325
    assert crc_threshold(scores, invented, 0.33) == 1.0
    assert crc_threshold(scores, invented, 0.3) == 0.0

def test_risk_is_controlled_and_better_scores_give_larger_masks():
    rng = np.random.default_rng(0)
    risks, sizes = [], {"v0": [], "random": [], "oracle": []}
    for _ in range(40):
        cal, test = _images(50, rng), _images(50, rng)
        for m in sizes:
            size, risk = evaluate(cal, test, m, 0.1, rng)
            sizes[m].append(size)
            if m == "v0":
                risks.append(risk)
    assert np.mean(risks) <= 0.1 + 0.01
    assert np.mean(sizes["random"]) < np.mean(sizes["v0"]) < np.mean(sizes["oracle"])

def test_combination_uses_both_scores():
    rng = np.random.default_rng(1)
    def images(n):
        out = []
        for _ in range(n):
            rho = rng.normal(0.3, 0.3, 200)
            a, b = rng.normal(0, 1, 200), rng.normal(0, 1, 200)
            # each score sees a different half of the noise around rho
            out.append({"rho": rho, "v0": 1 / (1 + np.exp(2 * rho - 0.4 + a)), "agree_gen4": -rho + 0.5 * b})
        return out
    cal, test = images(50), images(50)
    combo, _ = evaluate(cal, test, "combo_gen4", 0.1, rng)
    alone = max(evaluate(cal, test, m, 0.1, rng)[0] for m in ("v0", "agree_gen4"))
    assert combo > alone

def test_tta_views_are_eight_distinct_and_invertible():
    from data_tools.tta_views import forward, inverse
    a = np.random.default_rng(0).random((5, 7, 3))
    assert all(np.array_equal(inverse(forward(a, k), k), a) for k in range(8))
    assert len({forward(a, k).tobytes() for k in range(8)}) == 8

def test_sinsr_scores_follow_the_sample_variance(tmp_path):
    from PIL import Image
    from conformal_reliability import load_sinsr, rgb_to_lab
    rng = np.random.default_rng(0)
    hr = rng.random((64, 64, 3))
    (tmp_path / "D" / "hr").mkdir(parents=True)
    Image.fromarray((hr * 255).astype(np.uint8)).save(tmp_path / "D" / "hr" / "a.png")
    for m in range(9):   # the samples differ only in the right half
        x = hr.copy()
        x[:, 32:] = rng.random((64, 32, 3))
        (tmp_path / "D" / "sinsr" / f"s{m}").mkdir(parents=True)
        Image.fromarray((x * 255).astype(np.uint8)).save(tmp_path / "D" / "sinsr" / f"s{m}" / "a.png")
    img = load_sinsr(tmp_path, "D")[0]
    assert len(img["rho"]) == 16 and img["var_lab"].shape == img["var_hf"].shape == (16,)
    left = np.tile([True, True, False, False], 4)   # windows of the 4x4 grid, row-major
    assert img["var_lab"][left].max() < 1e-4 < img["var_lab"][~left].min()
    assert img["var_hf"][left].max() < img["var_hf"][~left].min()
    assert np.allclose(rgb_to_lab(np.ones((1, 3))), [[1, 0.5, 0.5]], atol=1e-4)

def test_tta_mean_is_the_rounded_pixel_mean(tmp_path):
    from PIL import Image
    from data_tools.tta_views import mean
    for d, v in (("a", 10), ("b", 13)):
        (tmp_path / d).mkdir()
        Image.fromarray(np.full((4, 4, 3), v, np.uint8)).save(tmp_path / d / "x.png")
    mean([tmp_path / "a", tmp_path / "b"], tmp_path / "m")
    assert (np.asarray(Image.open(tmp_path / "m" / "x.png")) == 12).all()   # round(11.5) = 12 (half to even)
