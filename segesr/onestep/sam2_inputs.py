"""
SAM 2 for the one-step models: the generator, the encoder of the perceptual loss and the SAM 2 conditions of SegESR
(segesr/utils/sam_utils.py, with the same settings as the training data, data_tools/sam_processing.py).
"""

import torch

from segesr.onestep.sam_branches import aggregate_masks
from segesr.utils import sam_utils as utils

def load_generator(size="large", device="cuda"):
    """The SAM 2.1 mask generator with the settings of the SegESR training data."""

    return utils.load_sam2(size, device=device, points_per_side=16, points_per_batch=128,
                                 stability_score_thresh=0.9)

def load_encoder(size="large", device="cuda"):
    """The frozen SAM 2.1 image encoder in fp16, for the SAM 2 perceptual loss."""

    encoder = utils.load_sam2(size, device=device).predictor.model.image_encoder
    encoder.requires_grad_(False)
    return encoder.eval().to(device, dtype=torch.float16)

@torch.no_grad()
def conditions(image, generator):
    """
    The SAM 2 inputs of the branches for one image (PIL): the image embeddings (1, 1152, 32, 32) and the aggregated
    mask map as a single mask (1, 1, 256, 256), both fp16 (what the branches use, much smaller than all the masks).
    """

    img_embeds, seg_logits = utils.compute_sam2_conditions(image, generator, max_masks=utils.MAX_MASKS)
    mask_map = aggregate_masks(seg_logits.squeeze(1).unsqueeze(0))
    return img_embeds.half(), mask_map.unsqueeze(1).half()
