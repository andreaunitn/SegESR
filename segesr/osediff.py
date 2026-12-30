"""
OSEDiff (one-step SD 2.1 SR, NeurIPS 2024) as the base model of the binary direction (roadmap: binary-osediff), with the
interface of FreqOrtho-SR (PiSASR_eval) that train.py, test.py and segesr/quant_calib.py use.

The official OSEDiff_test (preset/external/OSEDiff/osediff.py) is built with its LoRAs (UNet and VAE encoder) merged into
the weights: the UNet is then a plain SD 2.1 UNet (with the conv_in of OSEDiff) whose layers are binarized like those of
FreqOrtho-SR. The prompt is the empty one, as in PassionSR (quantized OSEDiff, stored empty-prompt embedding), not the
DAPE tags of the official OSEDiff: the comparison with PassionSR is on the same model.

Output of the one step: the DDPM step from t = 999, i.e. the x0 prediction (z - sqrt(1 - abar) * eps) / sqrt(abar)
(denoise(); FreqOrtho-SR: z - pred). Interface: unet, vae, text_encoder, timesteps1, encode_prompt, denoise,
extract_freq_features / set_freq_features_for_lora (no frequency features here), forward(default, c_t, prompt) ->
(seconds, image) as PiSASR_eval.
"""

import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OSEDIFF_DIR = ROOT / "preset" / "external" / "OSEDiff"
TIMESTEP = 999

def merge_lora(model):
    """The peft LoRA layers of the model merged into their base layers and replaced by them (released peft; the
    official merge_and_unload needs the authors' edited peft). Returns the number of merged layers."""

    from peft.tuners.lora import LoraLayer

    modules = dict(model.named_modules())
    merged = 0
    for name in reversed(list(modules)):
        module = modules[name]
        if not isinstance(module, LoraLayer):
            continue
        module.merge(adapter_names=list(module.lora_A.keys()))
        parent, _, child = name.rpartition(".")
        setattr(modules[parent] if parent else model, child, module.get_base_layer())
        merged += 1
    return merged

def x0_coefficients(scheduler, timestep=TIMESTEP):
    """(sqrt(abar), sqrt(1 - abar)) of the timestep: x0 = (z - b * eps) / a."""

    abar = scheduler.alphas_cumprod[timestep].double().item()
    return abar ** 0.5, (1 - abar) ** 0.5

def build_osediff(weights, sd_path, mixed_precision="fp32", device="cuda", vae_encoder_tiled_size=1024,
                  vae_decoder_tiled_size=224, latent_tiled_size=96, latent_tiled_overlap=32):
    """OSEDiff with merged LoRAs on `device` (the official class puts everything on CUDA)."""

    if str(OSEDIFF_DIR) not in sys.path:
        sys.path.insert(0, str(OSEDIFF_DIR))
    import osediff as official
    from diffusers import DDPMScheduler
    from transformers import AutoTokenizer, CLIPTextModel

    class OSEDiffSR(official.OSEDiff_test):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.args = types.SimpleNamespace(
                pretrained_model_name_or_path=sd_path, osediff_path=weights, mixed_precision=mixed_precision,
                vae_encoder_tiled_size=vae_encoder_tiled_size, vae_decoder_tiled_size=vae_decoder_tiled_size,
                latent_tiled_size=latent_tiled_size, latent_tiled_overlap=latent_tiled_overlap)
            self.device = torch.device(device)
            self.weight_dtype = torch.float16 if mixed_precision == "fp16" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
            self.text_encoder = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder")
            self.noise_scheduler = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")
            self.noise_scheduler.set_timesteps(1, device=self.device)
            self.vae = official.AutoencoderKL.from_pretrained(sd_path, subfolder="vae")
            self.unet = official.UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet")
            # the official checkpoint: tensors, ranks and module names (trusted, as in the official code)
            self.load_ckpt(torch.load(weights, map_location="cpu", weights_only=False))
            self.merged = merge_lora(self.unet), merge_lora(self.vae)
            # tiling after the merge: the hooks then hold the merged modules
            self._init_tiled_vae(encoder_tile_size=vae_encoder_tiled_size, decoder_tile_size=vae_decoder_tiled_size,
                                 vae_to_gpu=self.device.type == "cuda")
            for m in (self.unet, self.vae, self.text_encoder):
                m.to(self.device, dtype=self.weight_dtype).requires_grad_(False)
            self.timesteps = torch.tensor([TIMESTEP], device=self.device).long()
            self.timesteps1 = self.timesteps
            self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
            self.sqrt_abar, self.sqrt_one_minus_abar = x0_coefficients(self.noise_scheduler)

        def denoise(self, z, pred):
            """Output latents of the step (x0 prediction), as noise_scheduler.step from t = 999 with one step."""
            return (z - self.sqrt_one_minus_abar * pred) / self.sqrt_abar

        def extract_freq_features(self, img_lq):
            return None

        def set_freq_features_for_lora(self, freq_features=None):
            pass

        def set_eval(self):
            self.unet.eval(), self.vae.eval()

        def forward(self, default, c_t, prompt=""):
            """As PiSASR_eval: (seconds, image in [-1, 1]); the official forward (latent tiling, sampled latents)."""
            sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
            sync()
            start = time.time()
            image = official.OSEDiff_test.forward(self, c_t.to(self.weight_dtype), prompt)
            sync()
            return time.time() - start, image

    model = OSEDiffSR()
    print(f"OSEDiff from {weights}: LoRA merged into {model.merged[0]} UNet and {model.merged[1]} VAE layers", flush=True)
    model.set_eval()
    return model
