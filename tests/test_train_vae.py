"""train.py with a quantized VAE (checkpoint entry vae): the student encodes and decodes with the 8-bit VAE, the teacher
with a full-precision copy taken before load_lowbit and checkpoint_modules."""

import copy
import sys
import types

import pytest
import torch

from segesr.binary import FREQORTHO_DIR, checkpoint_modules, decoder_blocks
from segesr.lowbit import load_lowbit, pack_input, pack_weight, weight_step
from segesr.quant_calib import VAE_SKIP

diffusers = pytest.importorskip("diffusers")


def tiny_vae():
    torch.manual_seed(0)
    return diffusers.AutoencoderKL(block_out_channels=(8, 16), down_block_types=("DownEncoderBlock2D",) * 2,
                                   up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4, norm_num_groups=4,
                                   layers_per_block=1, sample_size=32).eval()


def tiled(vae):
    """The tiled VAE of FreqOrtho-SR (PiSASR_eval._init_tiled_vae), when its code is there."""
    sys.path.insert(0, str(FREQORTHO_DIR))
    try:
        from src.my_utils.vaehook import VAEHook
    except Exception:
        return False
    finally:
        sys.path.pop(0)
    for m, dec, size in ((vae.encoder, False, 1024), (vae.decoder, True, 224)):
        m.original_forward = m.forward
        m.forward = VAEHook(m, size, is_decoder=dec, fast_decoder=False, fast_encoder=False, color_fix=False,
                            to_gpu=False)
    return True


@torch.no_grad()
def vae_entry(vae, x):
    """8-bit weights and inputs for every layer outside VAE_SKIP, ranges observed on x."""
    layers = {n: m for n, m in vae.named_modules()
              if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)) and not n.startswith(VAE_SKIP)}
    ranges = {}

    def observe(name):
        def hook(module, inputs):
            v = inputs[0].float()
            lo, hi = v.amin().clamp_max(0), v.amax().clamp_min(0)
            old = ranges.get(name, (lo, hi))
            ranges[name] = torch.minimum(old[0], lo), torch.maximum(old[1], hi)
        return hook

    hooks = [m.register_forward_pre_hook(observe(n)) for n, m in layers.items()]
    vae.decode(vae.encode(x).latent_dist.mode())
    for h in hooks:
        h.remove()
    out = {"inputs": {}, "weights": {}}
    for n, m in layers.items():
        s = torch.ones(m.weight.shape[1])
        out["inputs"][n] = pack_input(*ranges[n], 8, s)
        out["weights"][n] = pack_weight(m.weight.float(), s, weight_step(m.weight.float(), 8), 8)
    return out


@pytest.mark.parametrize("with_tiles", [False, True])
def test_teacher_copy_stays_full_precision(with_tiles):
    import train
    vae = tiny_vae()
    if with_tiles and not tiled(vae):
        pytest.skip("FreqOrtho-SR code not found")
    x = torch.rand(1, 3, 32, 32) * 2 - 1
    entry = vae_entry(vae, x)
    original = {n: p.detach().clone() for n, p in vae.named_parameters()}
    with torch.no_grad():
        z_ref = train.vae_latents(vae, x)
        x_ref = vae.decode(z_ref / vae.config.scaling_factor).sample

    vae_fp = copy.deepcopy(vae).requires_grad_(False)   # the order of train.main
    load_lowbit(vae, entry)
    checkpoint_modules(decoder_blocks(vae))
    vae.requires_grad_(False)
    model = types.SimpleNamespace(vae=vae)

    if with_tiles:
        assert vae_fp.encoder.forward.net is vae_fp.encoder and vae_fp.decoder.forward.net is vae_fp.decoder
    with torch.no_grad():
        assert torch.equal(train.teacher_latents(z_ref, x, vae_fp), z_ref)
        zero = torch.zeros_like(z_ref)
        assert torch.equal(train.decode(model, z_ref, zero, vae_fp), x_ref.clamp(-1, 1))
        z = train.vae_latents(vae, x)
        assert not torch.equal(z, z_ref) and (z - z_ref).norm() < 0.05 * z_ref.norm()
    assert all(torch.equal(p, original[n]) for n, p in vae_fp.named_parameters())
    assert train.teacher_latents(z_ref, x) is z_ref

    pred = torch.zeros_like(z_ref, requires_grad=True)
    out = train.decode(model, z_ref, pred)   # the student decoder, recomputed in the backward pass
    with torch.no_grad():
        assert not torch.equal(out, x_ref.clamp(-1, 1))
        assert (out - x_ref.clamp(-1, 1)).norm() < 0.05 * x_ref.norm()
    out.square().sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
