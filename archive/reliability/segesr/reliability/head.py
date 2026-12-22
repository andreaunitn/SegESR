"""
Reliability head v0: a small CNN that maps (SR output, bicubic-upsampled LR) to one prediction per window of the SR
image (window = 16 pixels: 4 stride-2 stages), with two channels:
    0: logit of "invented" (the target rho of data_tools/reliability_targets.py below INVENTED_RHO);
    1: predicted rho (tanh).
The generator is not touched: the head only sees its output, so it applies to any SR model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INVENTED_RHO = 0.2   # windows with rho below this are "invented" (as in the kill test)
MIN_ENERGY = 1e-5    # windows whose high-passed SR energy is below this have no meaningful rho: excluded

def _norm(c):
    return nn.GroupNorm(8, c)

class ResBlock(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation), _norm(c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation), _norm(c))

    def forward(self, x):
        return F.silu(x + self.body(x))

class ReliabilityHead(nn.Module):
    """(B, 6, H, W) in [-1, 1] (SR, bicubic LR) -> (B, 2, H/16, W/16); H and W multiples of 16."""

    def __init__(self, widths=(32, 64, 128, 192), blocks=2, context_dilations=(2, 4)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, widths[0], 3, padding=1), _norm(widths[0]), nn.SiLU())
        stages, c = [], widths[0]
        for w in widths:
            stages.append(nn.Sequential(nn.Conv2d(c, w, 3, stride=2, padding=1), _norm(w), nn.SiLU(),
                                        *[ResBlock(w) for _ in range(blocks)]))
            c = w
        self.stages = nn.Sequential(*stages)
        self.context = nn.Sequential(*[ResBlock(c, d) for d in context_dilations])
        self.out = nn.Conv2d(c, 2, 1)
        self.window = 2 ** len(widths)

    def forward(self, sr, bic):
        if sr.shape[-1] % self.window or sr.shape[-2] % self.window:
            raise ValueError(f"Input size {tuple(sr.shape[-2:])} is not a multiple of {self.window}")
        y = self.out(self.context(self.stages(self.stem(torch.cat([sr, bic], 1)))))
        return torch.stack([y[:, 0], torch.tanh(y[:, 1])], 1)

def head_loss(pred, rho, valid, rho_weight=1.0):
    """BCE on "invented" plus smooth L1 on rho, averaged over the valid windows. pred (B, 2, h, w), rho/valid (B, h, w).
    Returns (loss, dict of the two terms)."""

    v = valid.float()
    n = v.sum().clamp(min=1)
    invented = (rho < INVENTED_RHO).float()
    bce = (F.binary_cross_entropy_with_logits(pred[:, 0], invented, reduction="none") * v).sum() / n
    reg = (F.smooth_l1_loss(pred[:, 1], rho, beta=0.1, reduction="none") * v).sum() / n
    return bce + rho_weight * reg, {"bce": bce.item(), "rho": reg.item()}

def rankdata(a):
    """Ranks from 1, ties get their average rank (scipy.stats.rankdata, numpy only)."""

    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    first = np.r_[True, s[1:] != s[:-1]]
    group = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(s)]
    avg = (starts + ends + 1) / 2   # mean of ranks starts+1 .. ends
    r = np.empty(len(a))
    r[order] = avg[group]
    return r

def auroc(score, label):
    """P(score of a positive > score of a negative), ties counted half. score, label: 1-D arrays."""

    label = np.asarray(label).astype(bool)
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))

def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
