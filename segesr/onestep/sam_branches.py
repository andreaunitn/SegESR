"""
SAM 2 branches for a one-step SD 2.1 super-resolution model (FreqOrtho-SR), with the hybrid scheme of SegESR.

The branches sit after each Transformer2DModel of the UNet (16 in SD 2.1), whose output h they change as

    h  ->  h + ZeroConv(SICA(h, SAM 2 image tokens))     SICA: cross-attention to the last Hiera stage
       ->  SMCA(h, mask map)                             spatial SMCA: h * (1 + gamma) + beta (as in SegESR)

The ZeroConv and the gamma/beta convs start at zero, so with the branches attached the model gives exactly the
output of the base model; the base model stays frozen and only the branches are trained.

Two options change the SMCA (both off by default): `mask_min_channels` keeps it only on the transformers with at
least that many channels (1280 in SD 2.1: the 6 coarse blocks, at 1/4 and 1/8 of the latent resolution), and
`mask_beta=False` drops beta, so the masks only rescale the features.

The branches are a separate module: they are attached to the UNet with forward hooks, so the UNet, its LoRA
adapters (PEFT) and its checkpoints stay as they are. The SAM 2 inputs are given for each forward pass with
`condition` (they do not go through the UNet arguments):

    branches = SamBranches(unet)
    branches.attach(unet)
    with branches.condition(img_embeds, seg_logits):
        model_pred = unet(latents, t, encoder_hidden_states=text).sample

For tiled inference, `region` gives the part of the image a tile covers, as fractions of the height and width:
the SAM 2 inputs, computed on the whole image, are cropped to it.
"""

import contextlib

import torch
from torch import nn
import torch.nn.functional as F

from segesr.models.sam_layers import SpatialMaskModulation, ZeroConv

# Channels of the last Hiera stage of SAM 2.1 large (the image embeddings of the SegESR training data)
SAM_IMAGE_DIM = 1152

# Side of the aggregated mask map: the full resolution of the SAM 2 mask logits, so that tiles keep detail
MASK_MAP_SIZE = 256

def transformer_names(unet):
    """Names of the Transformer2DModel modules of a diffusers UNet, in forward order."""

    return [name for name, module in unet.named_modules() if type(module).__name__ == "Transformer2DModel"]

def aggregate_masks(seg_logits, size=MASK_MAP_SIZE):
    """
    Eq. 3 of SegESR: the N mask logits upsampled to size x size and their pixel-wise maximum; all-zero maps (batch
    padding) are left out, and an image without masks gives all zeros.

    Args:
        seg_logits: (B, N, h, w) mask decoder logits.
    Returns:
        (B, size, size) aggregated mask logits.
    """

    logits = F.interpolate(seg_logits.float(), size=(size, size), mode="bilinear", align_corners=False)
    valid = seg_logits.flatten(2).abs().amax(dim=-1) > 0
    logits = logits.masked_fill(~valid[..., None, None], float("-inf"))
    aggregated = logits.amax(dim=1)
    return torch.where(torch.isfinite(aggregated), aggregated, torch.zeros_like(aggregated))

def crop_region(maps, region, min_size=1):
    """
    The part of (B, C, H, W) maps covering `region` = (top, bottom, left, right) fractions of the image, resampled to
    the same resolution per unit of image (at least `min_size` per side).
    """

    if region is None:
        return maps
    top, bottom, left, right = region
    height, width = maps.shape[-2:]
    out_h = max(min_size, round((bottom - top) * height))
    out_w = max(min_size, round((right - left) * width))
    # Bilinear sampling at the centres of the output cells (align_corners=False coordinates in [-1, 1])
    ys = top + (torch.arange(out_h, device=maps.device, dtype=torch.float32) + 0.5) / out_h * (bottom - top)
    xs = left + (torch.arange(out_w, device=maps.device, dtype=torch.float32) + 0.5) / out_w * (right - left)
    grid_y, grid_x = torch.meshgrid(ys * 2 - 1, xs * 2 - 1, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).expand(maps.shape[0], -1, -1, -1)
    return F.grid_sample(maps.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(maps.dtype)

def tile_starts(size, tile, overlap):
    """Offsets of the latent tiles along one side, as PiSASR_eval._predict_with_tiling of FreqOrtho-SR (test.py)."""

    count, end = 0, 0
    while end < size:
        end = max(count * tile - overlap * count, 0) + tile
        count += 1
    return [max(i * tile - overlap * i, 0) for i in range(count - 1)] + [size - tile]

class SamImageAttention(nn.Module):
    """
    SICA: cross-attention from the UNet features (queries) to the SAM 2 image tokens (keys and values). It returns
    the attention output only; the caller adds it to the features through a ZeroConv.
    """

    def __init__(self, channels, sam_dim=SAM_IMAGE_DIM, head_dim=64, norm_groups=32):
        super().__init__()
        self.heads = max(1, channels // head_dim)
        self.norm = nn.GroupNorm(min(norm_groups, channels), channels, eps=1e-6)
        self.sam_norm = nn.LayerNorm(sam_dim)
        self.to_q = nn.Linear(channels, channels, bias=False)
        self.to_k = nn.Linear(sam_dim, channels, bias=False)
        self.to_v = nn.Linear(sam_dim, channels, bias=False)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, hidden_states, tokens):
        """
        Args:
            hidden_states: (B, C, H, W) UNet features.
            tokens: (B, N, sam_dim) SAM 2 image tokens.
        Returns:
            (B, C, H, W) attention output.
        """

        batch, channels, height, width = hidden_states.shape
        x = self.norm(hidden_states).flatten(2).transpose(1, 2)
        t = self.sam_norm(tokens.to(x.dtype))

        def heads(y):
            return y.view(batch, -1, self.heads, channels // self.heads).transpose(1, 2)

        q, k, v = heads(self.to_q(x)), heads(self.to_k(t)), heads(self.to_v(t))
        out = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype))
        out = self.to_out(out.transpose(1, 2).reshape(batch, height * width, channels))
        return out.transpose(1, 2).reshape(batch, channels, height, width)

class SamBranches(nn.Module):
    """
    The SAM 2 branches of every Transformer2DModel of a UNet (see the module docstring).

    Args:
        unet: the UNet the branches are built for (only its structure is read).
        use_image: SICA, from the SAM 2 image embeddings.
        use_mask: spatial SMCA, from the SAM 2 mask logits.
        mask_min_channels: the SMCA only on the transformers with at least this many channels (0: on all of them).
        mask_beta: False leaves beta out of the SMCA (h * (1 + gamma)).
    """

    def __init__(self, unet, use_image=True, use_mask=True, mask_min_channels=0, mask_beta=True, sam_dim=SAM_IMAGE_DIM):
        super().__init__()
        if not (use_image or use_mask):
            raise ValueError("SamBranches needs at least one of use_image and use_mask.")
        self.use_image, self.use_mask = use_image, use_mask
        self.mask_min_channels, self.mask_beta = mask_min_channels, mask_beta
        modules = dict(unet.named_modules())
        self.targets = transformer_names(unet)
        channels = [modules[name].config.in_channels for name in self.targets]
        # Blocks without the SMCA hold an Identity, so the indices (and the checkpoint keys) stay those of the blocks
        self.mask_blocks = [i for i, c in enumerate(channels) if c >= mask_min_channels] if use_mask else []
        if use_mask and not self.mask_blocks:
            raise ValueError(f"No transformer has {mask_min_channels} channels or more (they have {sorted(set(channels))}).")

        self.image_attentions = nn.ModuleList([SamImageAttention(c, sam_dim) for c in channels]) if use_image else None
        self.image_out = nn.ModuleList([ZeroConv(c) for c in channels]) if use_image else None
        self.mask_modulations = nn.ModuleList([
            SpatialMaskModulation(c, use_beta=mask_beta) if i in self.mask_blocks else nn.Identity()
            for i, c in enumerate(channels)]) if use_mask else None

        self._handles = []
        self._tokens = None
        self._mask_map = None
        self.changes = None   # a list: forward_branch appends ||change|| / ||features|| of each block to it

    def attach(self, unet):
        """Adds the branches to the forward pass of `unet` (a UNet with the structure given at construction)."""

        if self._handles:
            raise RuntimeError("SamBranches are already attached.")
        modules = dict(unet.named_modules())
        if transformer_names(unet) != self.targets:
            raise ValueError("The UNet has a different structure from the one the branches were built for.")
        for index, name in enumerate(self.targets):
            self._handles.append(modules[name].register_forward_hook(self._hook(index)))

    def detach(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    @contextlib.contextmanager
    def condition(self, img_embeds=None, seg_logits=None, region=None):
        """
        The SAM 2 inputs of the forward passes run inside the context.

        Args:
            img_embeds: (B, sam_dim, h, w) SAM 2 image embeddings of the whole image (needed with use_image).
            seg_logits: (B, N, h, w) SAM 2 mask logits of the whole image, zero-padded (needed with use_mask).
            region: (top, bottom, left, right) fractions of the image covered by the UNet input, or None for all of it.
        """

        if self.use_image and img_embeds is None:
            raise ValueError("SICA needs the SAM 2 image embeddings.")
        if self.use_mask and seg_logits is None:
            raise ValueError("The spatial SMCA needs the SAM 2 mask logits.")
        if self.use_image:
            self._tokens = crop_region(img_embeds, region).flatten(2).transpose(1, 2)
        if self.use_mask:
            self._mask_map = crop_region(aggregate_masks(seg_logits).unsqueeze(1), region).squeeze(1)
        try:
            yield
        finally:
            self._tokens = self._mask_map = None

    def _hook(self, index):
        def hook(module, inputs, output):
            if self.use_image and self._tokens is None or self.use_mask and self._mask_map is None:
                raise RuntimeError("UNet called with SamBranches attached but outside `SamBranches.condition`.")
            hidden_states = output[0] if isinstance(output, tuple) else output.sample
            hidden_states = self.forward_branch(index, hidden_states)
            if isinstance(output, tuple):
                return (hidden_states,) + tuple(output[1:])
            output.sample = hidden_states
            return output
        return hook

    def forward_branch(self, index, hidden_states):
        """
        The branches of Transformer2DModel number `index` on its output (B, C, H, W). They run in float32 (or in the
        autocast dtype) whatever the dtype of the UNet, e.g. a UNet in fp16 at inference; the output keeps its dtype.
        """

        dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        before = hidden_states.detach() if self.changes is not None else None
        if self.use_image:
            tokens = self._tokens.float()
            if tokens.shape[0] != hidden_states.shape[0]:   # e.g. the conditional and unconditional halves of CFG
                tokens = tokens.repeat(hidden_states.shape[0] // tokens.shape[0], 1, 1)
            change = self.image_attentions[index](hidden_states, tokens)
            hidden_states = hidden_states + self.image_out[index](change).float()
        if self.use_mask and index in self.mask_blocks:
            mask_map = self._mask_map
            if mask_map.shape[0] != hidden_states.shape[0]:
                mask_map = mask_map.repeat(hidden_states.shape[0] // mask_map.shape[0], 1, 1)
            hidden_states = self.mask_modulations[index](hidden_states, mask_map).float()
        if before is not None:
            self.changes.append(((hidden_states.detach() - before).norm() / before.norm().clamp_min(1e-12)).item())
        return hidden_states.to(dtype)

    def config(self):
        """What is needed, with the state dict, to build the branches again (see `load_branches`)."""

        return {"use_image": self.use_image, "use_mask": self.use_mask, "mask_min_channels": self.mask_min_channels,
                "mask_beta": self.mask_beta, "targets": self.targets}

def save_branches(branches, path):
    torch.save({"config": branches.config(), "state_dict": {k: v.detach().cpu() for k, v in branches.state_dict().items()}}, path)

def load_branches(path, unet, map_location="cpu"):
    """Builds the branches saved in `path` for `unet` (SamBranches, or a GuideBranch) and loads their weights (not
    attached)."""

    saved = torch.load(path, map_location=map_location, weights_only=True)
    config = saved["config"]
    if config.get("kind") == "guide":   # the LR guidance branch (segesr/onestep/guide_branch.py)
        from segesr.onestep.guide_branch import GuideBranch
        branches = GuideBranch(unet, width=config["width"], blocks=config["blocks"])
        if branches.targets != config["targets"]:
            raise ValueError(f"{path} was saved for a UNet with a different structure.")
        branches.load_state_dict(saved["state_dict"])
        return branches
    # Checkpoints saved before mask_min_channels and mask_beta have the SMCA on every block, with beta
    branches = SamBranches(unet, use_image=config["use_image"], use_mask=config["use_mask"],
                           mask_min_channels=config.get("mask_min_channels", 0), mask_beta=config.get("mask_beta", True))
    if branches.targets != config["targets"]:
        raise ValueError(f"{path} was saved for a UNet with a different structure.")
    branches.load_state_dict(saved["state_dict"])
    return branches
