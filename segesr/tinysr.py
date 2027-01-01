"""
TinySR (CVPR 2026 Findings: TSD-SR on SD3 pruned in depth to 12 MMDiT blocks, tiny VAE, one step) as a base model of
the binary direction (roadmap: binary-tinysr), with the parts of the FreqOrtho-SR interface that train.py uses.

As its official test (preset/external/TinySR/test/test_tinysr.py): the LR image upscaled x4 (bicubic, 512 x 512, in
[-1, 1]) -> tiny VAE encoder -> latent z -> transformer at the fixed time step 1000 with the fixed pooled prompt
embedding (dataset/default/pool_embeds.pt) -> prediction p -> z - p -> tiny VAE decoder -> SR. The official LoRA is
merged into the transformer weights, so that the layers to binarize are plain Linear layers. The official model
computes its adaptive-norm parameters (time step and prompt are fixed) at its first forward and deletes those modules;
the adapter runs that forward once when building.

  encode_input(lq)       the transformer input: latent of the bicubic 512 x 512 input (train.py reads sr_bicubic/)
  run_unet(z)            z - transformer(z), the denoised latent (unet: the transformer, whose transformer_blocks.<i>
                         are the position groups block<i> of segesr/binary.py; the MSE of train.py between the outputs
                         of the student and of the full-precision model is that of the predictions)
  decode_output(f)       the SR image from the denoised latent (tiny VAE decoder)
  decoder_blocks()       the decoder layers to recompute in the backward pass of the LPIPS

The official output colour fix (AdaIN towards the LR) is test-time post-processing, left out of training and
validation for the student and the full-precision model alike. The official test runs the VAE with tiling; at 512 x
512 the adapter does not tile. Environment: ~/venvs/repro_sd3 (reproduce/tsdsr/setup.sh, diffusers 0.29.1).
"""

import contextlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
TINYSR_DIR = ROOT / "preset" / "external" / "TinySR"
TINYSR_WEIGHTS = ROOT / "preset" / "models" / "tinysr" / "checkpoint"
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "proj", "linear", "linear_1", "linear_2", "net.2"]   # official


class TinySR(nn.Module):
    """The official TinySR network split into input / transformer / decoder, with the FreqOrtho-SR attribute names."""

    def __init__(self, transformer, vae):
        super().__init__()
        self.unet, self.tiny_vae = transformer, vae
        self.vae = None             # train.py uses encode_input / decode_output instead
        self.text_encoder = None

    def encode_prompt(self, prompts):
        return torch.zeros(1, 1, 1, device=next(self.parameters()).device)

    def extract_freq_features(self, img_lq):
        return None

    def set_freq_features_for_lora(self, freq_features=None):
        pass

    def encode_input(self, lq):
        dtype = next(self.tiny_vae.parameters()).dtype
        return self.tiny_vae.encode(lq.to(dtype)).latents * self.tiny_vae.config.scaling_factor

    def run_unet(self, z):
        return z - self.unet(hidden_states=z, return_dict=False)[0]

    def decode_output(self, features):
        dtype = next(self.tiny_vae.parameters()).dtype
        return self.tiny_vae.decode(features.to(dtype) / self.tiny_vae.config.scaling_factor, return_dict=False)[0]

    def decoder_blocks(self):
        return list(self.tiny_vae.decoder.layers)

    def set_eval(self):
        self.eval()

    def forward(self, lq):
        """SR image in [-1, 1] from the bicubic x4 input in [-1, 1] (sides multiples of 16; no colour fix)."""
        return self.decode_output(self.run_unet(self.encode_input(lq)))


def build_tinysr(weights, sd_path=None, mixed_precision="fp32", device="cuda", rank=64):
    """TinySR as in its official test.py (pruned backbone, official LoRA merged, separable tiny VAE, fixed pooled
    prompt and time step 1000); weights: the checkpoint/ folder of the official release (default
    preset/models/tinysr/checkpoint). sd_path is not used (TinySR carries its own backbone)."""

    if str(TINYSR_DIR) not in sys.path:
        sys.path.insert(0, str(TINYSR_DIR))
    from diffusers import StableDiffusion3Pipeline
    from peft import LoraConfig
    from models.tinysr.tinysd3 import TinySD3Transformer2DModel
    from models.vae.autoencoder_tiny import AutoencoderTiny
    from utils.util import load_lora_state_dict

    weights = Path(weights or TINYSR_WEIGHTS).resolve()
    # its patch embedding loads dataset/cache/pos_embed.pt (saved on a GPU) from the working folder
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{"map_location": "cpu", **k})
    try:
        with contextlib.chdir(TINYSR_DIR):
            transformer = TinySD3Transformer2DModel.from_pretrained(weights / "tinybackbone" / "prune-12-merge-tinysr",
                                                                    subfolder="transformer", torch_dtype=torch.float32,
                                                                    low_cpu_mem_usage=False, ignore_mismatched_sizes=True)
    finally:
        torch.load = load
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    transformer.enable_adapters()
    load_lora_state_dict(StableDiffusion3Pipeline.lora_state_dict(str(weights / "tinysr"),
                                                                  weight_name="transformer.safetensors"), transformer)
    transformer = transformer.merge_and_unload()
    if any("lora_" in n for n, _ in transformer.named_modules()):
        raise SystemExit("TinySR: LoRA layers left after merging")
    vae = AutoencoderTiny.from_pretrained(weights / "vae" / "separable", torch_dtype=torch.float32)
    transformer.to(device).requires_grad_(False).eval()
    vae.to(device).requires_grad_(False).eval()
    # First forward, as the official code: computes the adaptive-norm parameters from the fixed time step and pooled
    # prompt, then deletes the time embedding and the adaptive-norm modules (every later forward reuses them)
    pooled = torch.load(TINYSR_DIR / "dataset" / "default" / "pool_embeds.pt", map_location=device).float()
    with torch.no_grad():
        transformer(hidden_states=torch.zeros(1, transformer.config.in_channels, 64, 64, device=device),
                    timestep=torch.tensor([1000.0], device=device), pooled_projections=pooled, return_dict=False)
    model = TinySR(transformer, vae)
    dtype = torch.float16 if mixed_precision == "fp16" else torch.float32
    model.to(device, dtype=dtype).requires_grad_(False)
    model.set_eval()
    print(f"TinySR from {weights}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters (transformer "
          f"{sum(p.numel() for p in transformer.parameters()) / 1e6:.0f}M, LoRA merged)", flush=True)
    return model
