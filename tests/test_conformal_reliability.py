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
