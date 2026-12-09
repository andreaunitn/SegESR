"""
LR guidance branch for a one-step SD 2.1 super-resolution model (FreqOrtho-SR), after GuideSR (arXiv 2505.00687).

FreqOrtho-SR sees the LR image only through the VAE, at 1/8 of its resolution. On RealSR and DRealSR its outputs are
~1 dB worse than bicubic in the lowest frequency band (content the LR already has) and carry 2-3.5x the high-frequency
energy of the GT (invented texture). The branch gives the UNet the LR pixels directly:

    LR image (the model input, x4 upsampled)  ->  full-resolution blocks (convs + channel attention)
              ->  pixel-unshuffle x8  ->  a feature pyramid at 1/8, 1/16, 1/32, 1/64 of the image
                  (the resolutions of the UNet levels)

and after each Transformer2DModel of the UNet (16 in SD 2.1) its output h becomes

    h  ->  h + ZeroProj(feature map of its level)        ZeroProj: 1x1 conv that starts at zero

so with the branch attached the model gives exactly the output of the base model, which stays frozen. The hooks and
the tiling follow segesr/onestep/sam_branches.py: the pyramid is computed once per image (`encode`) and, for a tile,
cropped to the region it covers (`condition`):

    branch = GuideBranch(unet)
    branch.attach(unet)
    with branch.condition(branch.encode(lr_image)):
        model_pred = unet(latents, t, encoder_hidden_states=text).sample

NB: the pyramid is computed outside the UNet, so the UNet must not use (reentrant) gradient checkpointing in training.
"""

import contextlib

import torch
from torch import nn
import torch.nn.functional as F

from segesr.onestep.sam_branches import crop_region, transformer_names

# Feature channels of the pyramid levels (1/8, 1/16, 1/32, 1/64 of the image); a UNet with fewer levels uses the first
LEVEL_CHANNELS = (128, 256, 256, 256)

class FullResBlock(nn.Module):
    """Residual block at the image resolution: two 3x3 convs and squeeze-and-excitation channel attention."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1))
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // reduction, 1), nn.SiLU(),
                                       nn.Conv2d(channels // reduction, channels, 1), nn.Sigmoid())

    def forward(self, x):
        y = self.body(x)
        return x + y * self.attention(y)

class GuideEncoder(nn.Module):
    """LR image (B, 3, H, W) in [-1, 1] -> feature maps at 1/8, 1/16, ... of it (H and W padded to a multiple of 8)."""

    def __init__(self, levels, width=32, blocks=2, level_channels=LEVEL_CHANNELS):
        super().__init__()
        if levels > len(level_channels):
            raise ValueError(f"At most {len(level_channels)} levels.")
        channels = list(level_channels[:levels])
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), *[FullResBlock(width) for _ in range(blocks)])
        self.to_first = nn.Sequential(nn.Conv2d(width * 64, channels[0], 1), nn.SiLU(),
                                      nn.Conv2d(channels[0], channels[0], 3, padding=1))
        self.downs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(c_out, c_out, 3, padding=1))
            for c_in, c_out in zip(channels[:-1], channels[1:])])
        self.channels = channels

    def forward(self, image):
        h, w = image.shape[-2:]
        image = F.pad(image, (0, -w % 8, 0, -h % 8), mode="replicate")
        x = self.to_first(F.pixel_unshuffle(self.stem(image), 8))
        maps = [x]
        for down in self.downs:
            x = down(x)
            maps.append(x)
        return maps

def unet_level(name, num_down, num_up):
    """Pyramid level of a transformer from its block: down_blocks.i -> i, mid_block -> the deepest down level,
    up_blocks.j -> num_up - 1 - j (SD 2.1: down 0..2 and up 1..3 at 1, 1/2, 1/4 of the latent, mid at 1/8)."""

    parts = name.split(".")
    if parts[0] == "down_blocks":
        return int(parts[1])
    if parts[0] == "mid_block":
        return num_down - 1
    if parts[0] == "up_blocks":
        return num_up - 1 - int(parts[1])
    raise ValueError(f"Unexpected transformer {name}")

class GuideBranch(nn.Module):
    """The LR guidance branch of every Transformer2DModel of a UNet (see the module docstring)."""

    kind = "guide"

    def __init__(self, unet, width=32, blocks=2):
        super().__init__()
        modules = dict(unet.named_modules())
        self.targets = transformer_names(unet)
        self.width, self.blocks = width, blocks
        num_down, num_up = len(unet.down_blocks), len(unet.up_blocks)
        self.levels = [unet_level(name, num_down, num_up) for name in self.targets]
        self.encoder = GuideEncoder(num_down, width, blocks)
        self.guide_out = nn.ModuleList()
        for name, level in zip(self.targets, self.levels):
            conv = nn.Conv2d(self.encoder.channels[level], modules[name].config.in_channels, 1)
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
            self.guide_out.append(conv)
        self._handles = []
        self._maps = None
        self.changes = None   # a list: forward_branch appends ||change|| / ||features|| of each block to it

    def attach(self, unet):
        if self._handles:
            raise RuntimeError("GuideBranch is already attached.")
        if transformer_names(unet) != self.targets:
            raise ValueError("The UNet has a different structure from the one the branch was built for.")
        modules = dict(unet.named_modules())
        for index, name in enumerate(self.targets):
            self._handles.append(modules[name].register_forward_hook(self._hook(index)))

    def detach(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def encode(self, image):
        """The feature pyramid of the whole LR image (B, 3, H, W) in [-1, 1], in float32."""

        return self.encoder(image.float())

    @contextlib.contextmanager
    def condition(self, maps, region=None):
        """
        The feature pyramid (from `encode`) of the forward passes run inside the context.
        region: (top, bottom, left, right) fractions of the image covered by the UNet input, or None for all of it.
        """

        self._maps = [crop_region(m, region) for m in maps]
        try:
            yield
        finally:
            self._maps = None

    def _hook(self, index):
        def hook(module, inputs, output):
            if self._maps is None:
                raise RuntimeError("UNet called with GuideBranch attached but outside `GuideBranch.condition`.")
            hidden_states = output[0] if isinstance(output, tuple) else output.sample
            hidden_states = self.forward_branch(index, hidden_states)
            if isinstance(output, tuple):
                return (hidden_states,) + tuple(output[1:])
            output.sample = hidden_states
            return output
        return hook

    def forward_branch(self, index, hidden_states):
        """h + ZeroProj(features of its level), in float32 (or the autocast dtype); the output keeps the dtype of h."""

        dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        features = self._maps[self.levels[index]].float()
        if features.shape[-2:] != hidden_states.shape[-2:]:   # odd latent sizes, or a tile rounded differently
            features = F.interpolate(features, size=hidden_states.shape[-2:], mode="bilinear", align_corners=False)
        if features.shape[0] != hidden_states.shape[0]:      # e.g. the conditional and unconditional halves of CFG
            features = features.repeat(hidden_states.shape[0] // features.shape[0], 1, 1, 1)
        change = self.guide_out[index](features).float()
        if self.changes is not None:
            self.changes.append((change.detach().norm() / hidden_states.detach().norm().clamp_min(1e-12)).item())
        return (hidden_states + change).to(dtype)

    def config(self):
        return {"kind": self.kind, "width": self.width, "blocks": self.blocks, "targets": self.targets}
