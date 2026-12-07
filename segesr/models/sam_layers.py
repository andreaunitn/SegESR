"""
SAM 2 layers shared by the SegESR UNet (segesr/models/unet_2d_blocks.py) and the one-step models
(segesr/onestep/sam_branches.py). Plain torch, so that they also load with the newer diffusers of the one-step models.
"""

import torch
from torch import nn
import torch.nn.functional as F


class SpatialMaskModulation(nn.Module):
    """
    Spatial SMCA: the aggregated mask map (Eq. 3) modulates the block input pixel by pixel, as in SPADE:
    out = h * (1 + gamma) + beta, with gamma and beta computed by small convs from the map resized to the block
    resolution. The two output convs start at zero, so the branch starts as the identity (out = h).
    With use_beta=False there is no beta: the masks only rescale the features (out = h * (1 + gamma)).
    """

    def __init__(self, channels, hidden_channels=128, use_beta=True):
        super().__init__()
        self.shared = nn.Sequential(nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1), nn.SiLU())
        self.to_gamma = nn.Conv2d(hidden_channels, channels, kernel_size=3, padding=1)
        self.to_beta = nn.Conv2d(hidden_channels, channels, kernel_size=3, padding=1) if use_beta else None
        for conv in (self.to_gamma, self.to_beta):
            if conv is not None:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)

    def forward(self, hidden_states, mask_map):
        """
        Args:
            hidden_states (torch.Tensor): (B, C, h, w) block input.
            mask_map (torch.Tensor): (B, 128, 128) aggregated mask logits.
        """

        probabilities = torch.sigmoid(mask_map.float()).unsqueeze(1)
        probabilities = F.interpolate(probabilities, size=hidden_states.shape[-2:], mode="bilinear", align_corners=False, antialias=True)
        features = self.shared(probabilities.to(self.to_gamma.weight.dtype))
        out = hidden_states * (1 + self.to_gamma(features).to(hidden_states.dtype))
        if self.to_beta is not None:
            out = out + self.to_beta(features).to(hidden_states.dtype)
        return out


class ZeroConv(nn.Conv2d):
    """1x1 conv that starts at zero (as the zero convs of ControlNet): a branch behind it adds nothing at first."""

    def __init__(self, channels):
        super().__init__(channels, channels, kernel_size=1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
