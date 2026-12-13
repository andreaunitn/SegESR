"""
Data of the reliability head: (SR output, bicubic-upsampled LR, rho, valid) per image.

Training (LSDIR): SR outputs in <root>/<sr>/, LR in <root>/lr/, targets in <root>/reliability/<stem>.npy
(data_tools/reliability_targets.py: float16 (3, h, w) = rho, e_sr, e_gt). The bicubic upsampling of the LR is computed
here with PIL, the same way at training and at test time.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from segesr.reliability.head import MIN_ENERGY

def load_pair(sr_path, lr_path):
    """SR and bicubic-upsampled LR as (3, H, W) tensors in [-1, 1]."""

    sr = Image.open(sr_path).convert("RGB")
    bic = Image.open(lr_path).convert("RGB").resize(sr.size, Image.BICUBIC)
    return TF.to_tensor(sr) * 2 - 1, TF.to_tensor(bic) * 2 - 1

def target_maps(stats):
    """rho and valid (h, w) tensors from the (3, h, w) targets."""

    stats = torch.as_tensor(np.asarray(stats, dtype=np.float32))
    return stats[0], stats[1] > MIN_ENERGY

class ReliabilityData(Dataset):
    """Images of `names` (stems), with random flips and 90 degree rotations if `augment` (the window grid maps onto
    itself, and rho of a window does not change)."""

    def __init__(self, root, names, sr_dir="sr_freqortho", augment=False):
        self.root, self.names, self.sr_dir, self.augment = Path(root), list(names), sr_dir, augment

    @staticmethod
    def stems(root, sr_dir="sr_freqortho"):
        """Stems with an SR output, an LR image and targets, sorted."""

        root = Path(root)
        have = lambda d, ext: {p.stem for p in (root / d).glob(f"*{ext}")}
        return sorted(have("reliability", ".npy") & have(sr_dir, ".png") & have("lr", ".png"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        sr, bic = load_pair(self.root / self.sr_dir / f"{name}.png", self.root / "lr" / f"{name}.png")
        rho, valid = target_maps(np.load(self.root / "reliability" / f"{name}.npy"))
        if sr.shape[-1] != 16 * rho.shape[-1] or sr.shape[-2] != 16 * rho.shape[-2]:
            raise ValueError(f"{name}: image {tuple(sr.shape[-2:])} and targets {tuple(rho.shape)} do not match")
        if self.augment:
            k = int(torch.randint(4, ()))
            flip = bool(torch.randint(2, ()))
            def t(x):
                x = torch.rot90(x, k, (-2, -1))
                return torch.flip(x, (-1,)) if flip else x
            sr, bic, rho, valid = t(sr), t(bic), t(rho), t(valid)
        return {"sr": sr, "bic": bic, "rho": rho, "valid": valid, "name": name}
