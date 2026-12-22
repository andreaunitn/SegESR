import itertools

import numpy as np
import pytest
import torch
from PIL import Image

from segesr.reliability.data import ReliabilityData, load_pair
from segesr.reliability.head import ReliabilityHead, auroc, head_loss, rankdata, spearman

def test_head_predicts_one_value_pair_per_window():
    head = ReliabilityHead()
    sr, bic = torch.zeros(2, 3, 64, 96), torch.zeros(2, 3, 64, 96)
    pred = head(sr, bic)
    assert pred.shape == (2, 2, 4, 6)
    assert pred[:, 1].abs().max() <= 1   # rho is a tanh
    with pytest.raises(ValueError):
        head(torch.zeros(1, 3, 72, 64), torch.zeros(1, 3, 72, 64))

def test_rankdata_averages_ties():
    assert rankdata([3, 1, 3, 2]).tolist() == [3.5, 1, 3.5, 2]

def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    score, label = rng.integers(0, 5, 200), rng.random(200) < 0.3
    pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a, b in itertools.product(score[label], score[~label])]
    assert auroc(score, label) == pytest.approx(np.mean(pairs))
    assert auroc(label.astype(float), label) == 1.0
    assert spearman(score, score) == pytest.approx(1.0)

def test_loss_ignores_invalid_windows():
    pred = torch.randn(1, 2, 2, 2)
    rho = torch.tensor([[[0.9, -0.1], [0.5, 0.0]]])
    valid = torch.tensor([[[True, True], [False, True]]])
    other = pred.clone()
    other[0, :, 1, 0] += 5   # change only the invalid window
    assert head_loss(pred, rho, valid)[0].item() == pytest.approx(head_loss(other, rho, valid)[0].item())

def _toy_data(root):
    for d in ("sr_freqortho", "lr", "reliability"):
        (root / d).mkdir()
    sr = np.zeros((64, 64, 3), np.uint8)
    sr[0:16, 16:32] = 255   # bright window at (0, 1)
    Image.fromarray(sr).save(root / "sr_freqortho" / "a.png")
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(root / "lr" / "a.png")
    stats = np.zeros((3, 4, 4), np.float16)
    stats[0, 0, 1] = 1   # rho marks the same window
    stats[1] = 1         # all windows valid
    stats[1, 3, 3] = 0   # but this one
    np.save(root / "reliability" / "a.npy", stats)

def test_augmentation_moves_images_and_targets_together(tmp_path):
    _toy_data(tmp_path)
    assert ReliabilityData.stems(tmp_path) == ["a"]
    data = ReliabilityData(tmp_path, ["a"], augment=True)
    torch.manual_seed(0)
    for _ in range(20):
        b = data[0]
        windows = b["sr"][0].reshape(4, 16, 4, 16).mean((1, 3))   # mean per window, -1 dark, 1 bright
        assert torch.equal(windows > 0, b["rho"] > 0.5)
        assert b["valid"].sum() == 15
    assert data[0]["bic"].shape == (3, 64, 64)

def test_load_pair_upsamples_the_lr(tmp_path):
    _toy_data(tmp_path)
    sr, bic = load_pair(tmp_path / "sr_freqortho" / "a.png", tmp_path / "lr" / "a.png")
    assert sr.shape == bic.shape == (3, 64, 64) and sr.min() == -1 and sr.max() == 1
