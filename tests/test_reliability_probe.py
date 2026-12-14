import torch

from data_tools.unet_features import pool_to_grid
from segesr.reliability.head import ReliabilityHead, head_loss
from segesr.reliability.probe import Probe, ProbeData, channel_stats, collate_eval, v0_features
from test_reliability_head import _toy_data   # pytest puts tests/ on the path

UNET = {"up0": (1280, 2), "up1": (1280, 4), "up2": (640, 4), "up3": (320, 4)}   # channels, side on a 4x4 grid

def _unet_feats(batch=1):
    return {k: torch.randn(batch, c, s, s) for k, (c, s) in UNET.items()}

def test_v0_features_are_on_the_window_grid():
    head = ReliabilityHead()
    f = v0_features(head, torch.zeros(2, 3, 64, 96), torch.zeros(2, 3, 64, 96))
    assert f.shape == (2, 192, 4, 6)

def test_probe_upsamples_coarse_sources_to_the_finest_grid():
    feats = _unet_feats(2)
    feats["v0"] = torch.randn(2, 192, 4, 4)
    probe = Probe({"v0": 192, **{k: c for k, (c, _) in UNET.items()}})
    pred = probe(feats)
    assert pred.shape == (2, 2, 4, 4) and pred[:, 1].abs().max() <= 1
    only_v0 = Probe({"v0": 192})
    assert only_v0(feats).shape == (2, 2, 4, 4)   # extra sources are ignored

def test_probe_learns_a_signal_present_only_in_one_source():
    torch.manual_seed(0)
    feats = _unet_feats(8)
    rho = torch.where(feats["up1"][:, 0] > 0, 0.9, -0.1)
    valid = torch.ones_like(rho, dtype=torch.bool)
    probe = Probe({k: c for k, (c, _) in UNET.items()}, proj=16, width=32)
    opt = torch.optim.Adam(probe.parameters(), 1e-2)
    first = None
    for _ in range(60):
        loss, _ = head_loss(probe(feats), rho, valid)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5 * first

def test_pool_to_grid_pools_only_finer_maps():
    x = torch.arange(16.).reshape(1, 4, 4)
    assert torch.equal(pool_to_grid(x, (2, 2)), torch.tensor([[[2.5, 4.5], [10.5, 12.5]]]))
    assert pool_to_grid(x, (8, 8)) is x

def test_probe_data_adds_the_unet_features(tmp_path):
    _toy_data(tmp_path)
    fdir = tmp_path / "features"
    fdir.mkdir()
    assert ProbeData.stems(tmp_path, fdir) == []
    torch.save({**{k: v[0].half() for k, v in _unet_feats().items()}, "psnr": 50.0}, fdir / "a.pt")
    assert ProbeData.stems(tmp_path, fdir) == ["a"]
    item = ProbeData(tmp_path, ["a"], fdir)[0]
    assert item["up0"].shape == (1280, 2, 2) and item["up3"].dtype == torch.float16 and "psnr" not in item
    b = collate_eval([item])
    assert b["sr"].shape == (1, 3, 64, 64) and b["name"] == "a"

def test_channel_stats_and_standardization():
    torch.manual_seed(0)
    a = [{"up1": torch.randn(4, 3, 4, 4) * torch.tensor([1., 10., 100.]).view(1, 3, 1, 1) + 5} for _ in range(3)]
    stats = channel_stats(a)
    x = torch.cat([b["up1"] for b in a]).transpose(0, 1).reshape(3, -1)
    assert torch.allclose(stats["up1"][0], x.mean(1), atol=1e-4)
    assert torch.allclose(stats["up1"][1], x.std(1, unbiased=False), rtol=1e-4)
    probe = Probe({"up1": 3}, proj=8, width=16)
    before = probe(a[0])
    probe.set_norm({**stats, "v0": (torch.zeros(192), torch.ones(192))})   # unused sources are ignored
    assert not torch.allclose(before, probe(a[0]))
    assert "mean_up1" in probe.state_dict()
