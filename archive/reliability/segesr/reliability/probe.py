"""
Probes of test v1 of the reliability maps: does the FreqOrtho UNet know something about invented detail that its output
does not show? Small heads with the same outputs and loss as the v0 head (head.py), on a dict of feature maps:
    "v0"          the last features of the frozen v0 head (192 channels on the window grid), from (SR, bicubic LR);
    "up0".."up3"  the decoder block outputs of the UNet (data_tools/unet_features.py).
Each source is standardized per channel (mean and std of the training features, set_norm; identity until set), projected
to `proj` channels (1x1 conv) and resized to the window grid (bilinear, up0 only), then the concatenation goes through
the same small body for every probe.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from segesr.reliability.data import ReliabilityData
from segesr.reliability.head import ResBlock, _norm

UNET_KEYS = ("up0", "up1", "up2", "up3")

class Probe(nn.Module):
    """dict of (B, C_k, h_k, w_k) -> (B, 2, h, w) with (h, w) the grid of the finest source: logit of "invented" and
    predicted rho (tanh), as ReliabilityHead."""

    def __init__(self, channels, proj=64, width=128):
        super().__init__()
        self.keys = sorted(channels)
        for k in self.keys:
            self.register_buffer(f"mean_{k}", torch.zeros(1, channels[k], 1, 1))
            self.register_buffer(f"std_{k}", torch.ones(1, channels[k], 1, 1))
        self.proj = nn.ModuleDict({k: nn.Sequential(nn.Conv2d(channels[k], proj, 1), _norm(proj), nn.SiLU())
                                   for k in self.keys})
        self.body = nn.Sequential(nn.Conv2d(proj * len(self.keys), width, 3, padding=1), _norm(width), nn.SiLU(),
                                  ResBlock(width), ResBlock(width))
        self.out = nn.Conv2d(width, 2, 1)

    def set_norm(self, stats):
        """stats: {source: (mean (C,), std (C,))}; sources this probe does not use are ignored."""

        for k in self.keys:
            mean, std = stats[k]
            getattr(self, f"mean_{k}").copy_(mean.view(1, -1, 1, 1))
            getattr(self, f"std_{k}").copy_(std.clamp(min=1e-3).view(1, -1, 1, 1))

    def forward(self, feats):
        grid = max((feats[k].shape[-2:] for k in self.keys), key=lambda s: s[0] * s[1])
        xs = []
        for k in self.keys:
            x = self.proj[k]((feats[k].float() - getattr(self, f"mean_{k}")) / getattr(self, f"std_{k}"))
            if x.shape[-2:] != grid:
                x = F.interpolate(x, size=tuple(grid), mode="bilinear", align_corners=False)
            xs.append(x)
        y = self.out(self.body(torch.cat(xs, 1)))
        return torch.stack([y[:, 0], torch.tanh(y[:, 1])], 1)

def v0_features(head, sr, bic):
    """Last features of a ReliabilityHead (before its output conv), (B, C, H/16, W/16)."""

    return head.context(head.stages(head.stem(torch.cat([sr, bic], 1))))

@torch.no_grad()
def channel_stats(batches):
    """{source: (mean (C,), std (C,))} over all positions of an iterable of feature dicts {source: (B, C, h, w)}."""

    acc = {}
    for feats in batches:
        for k, x in feats.items():
            x = x.double().transpose(0, 1).reshape(x.shape[1], -1)
            n, s, s2 = acc.get(k, (0, 0, 0))
            acc[k] = (n + x.shape[1], s + x.sum(1), s2 + (x * x).sum(1))
    return {k: ((s / n).float(), (s2 / n - (s / n) ** 2).clamp(min=0).sqrt().float()) for k, (n, s, s2) in acc.items()}

def load_unet_features(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return {k: saved[k] for k in UNET_KEYS}

class ProbeData(ReliabilityData):
    """ReliabilityData (no augmentation: the UNet features are not rotation invariant) plus the UNet features of each
    image from `feature_dir`/<stem>.pt."""

    def __init__(self, root, names, feature_dir, sr_dir="sr_freqortho"):
        super().__init__(root, names, sr_dir, augment=False)
        self.feature_dir = Path(feature_dir)

    @staticmethod
    def stems(root, feature_dir, sr_dir="sr_freqortho"):
        have = {p.stem for p in Path(feature_dir).glob("*.pt")}
        return [n for n in ReliabilityData.stems(root, sr_dir) if n in have]

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item.update(load_unet_features(self.feature_dir / f"{item['name']}.pt"))
        return item

def collate_eval(items):
    """Test images of different sizes: a batch of one."""

    (item,) = items
    return {k: (v[None] if torch.is_tensor(v) else v) for k, v in item.items()}

def to_numpy(*xs):
    return [x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x) for x in xs]
