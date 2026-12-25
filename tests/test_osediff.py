"""OSEDiff as base of the binary recipe (segesr/osediff.py, train.py --base osediff, test.py): the x0 step matches the
DDPM scheduler, the LoRA merge keeps the outputs, the base model is chosen and checked as documented.
The whole model on CPU (SD 2.1 weights, a few GB): SEGESR_SLOW=1."""

import os
import types
from pathlib import Path

import pytest
import torch

import train
from segesr.binary import DEFAULT_WEIGHTS, denoised
from segesr.osediff import OSEDIFF_DIR, TIMESTEP, merge_lora, x0_coefficients

ROOT = Path(__file__).resolve().parent.parent
SD = ROOT / "preset/models/stable-diffusion-2-1-base"
diffusers = pytest.importorskip("diffusers")


def scheduler():
    if not SD.exists():
        pytest.skip("SD 2.1-base not here")
    s = diffusers.DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    s.set_timesteps(1)
    return s


def test_x0_step_matches_the_official_scheduler_step():
    s = scheduler()
    a, b = x0_coefficients(s)
    torch.manual_seed(0)
    z, eps = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    official = s.step(eps, torch.tensor([TIMESTEP]), z, return_dict=True).prev_sample
    model = types.SimpleNamespace(denoise=lambda z, pred: (z - b * pred) / a)
    assert torch.allclose(denoised(model, z, eps), official, atol=1e-4, rtol=1e-4)


def test_denoised_is_z_minus_pred_without_a_denoise_method():
    z, pred = torch.randn(1, 4, 4, 4), torch.randn(1, 4, 4, 4)
    assert torch.equal(denoised(types.SimpleNamespace(), z, pred), z - pred)


def test_merge_lora_keeps_the_outputs_and_leaves_plain_layers():
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(8, 4, 1))
    config = peft.LoraConfig(r=4, target_modules=["0", "2"], init_lora_weights="gaussian")
    net = peft.inject_adapter_in_model(config, net)
    for n, p in net.named_parameters():
        if "lora_B" in n:   # gaussian init leaves B at 0: make the LoRA count
            torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(2, 3, 6, 6)
    before = net(x)
    assert merge_lora(net) == 2
    assert not any("lora" in n for n, _ in net.named_parameters())
    assert all(type(m) in (torch.nn.Conv2d, torch.nn.ReLU, torch.nn.Sequential) for m in net.modules())
    assert torch.allclose(net(x), before, atol=1e-5)


def test_train_base_arguments():
    args = train.parse_args(["--output_dir", "x", "--base", "osediff"])
    assert args.init_weights == DEFAULT_WEIGHTS["osediff"]
    assert train.parse_args(["--output_dir", "x"]).init_weights == DEFAULT_WEIGHTS["freqortho"]
    with pytest.raises(SystemExit):
        train.parse_args(["--output_dir", "x", "--base", "osediff", "--mode", "calib"])


def test_runs_without_base_in_their_config_resume_as_freqortho(tmp_path):
    args = train.parse_args(["--output_dir", str(tmp_path)])
    train.check_config(tmp_path, args)
    cfg = (tmp_path / "config.json").read_text().replace('"base": "freqortho",', "")
    assert '"base"' not in cfg
    (tmp_path / "config.json").write_text(cfg)
    train.check_config(tmp_path, args)   # an old run: no base means FreqOrtho-SR
    with pytest.raises(SystemExit):
        train.check_config(tmp_path, train.parse_args(["--output_dir", str(tmp_path), "--base", "osediff",
                                                       "--init_weights", args.init_weights]))


@pytest.mark.skipif(os.environ.get("SEGESR_SLOW") != "1", reason="whole OSEDiff on CPU: SEGESR_SLOW=1")
def test_whole_osediff_on_cpu():
    from segesr.binary import binarizable
    from segesr.osediff import build_osediff

    weights = ROOT / DEFAULT_WEIGHTS["osediff"]
    if not (OSEDIFF_DIR.exists() and weights.exists() and SD.exists()):
        pytest.skip("OSEDiff code or weights not here")
    model = build_osediff(str(weights), str(SD), device="cpu")
    assert model.merged[0] > 0 and model.merged[1] > 0
    assert not any("lora" in n for n, _ in model.unet.named_parameters())
    assert len(binarizable(model.unet)) > 0
    lq = torch.rand(1, 3, 64, 64) * 2 - 1
    seconds, image = model(True, lq, "")
    assert image.shape == (1, 3, 64, 64) and image.abs().max() <= 1
    prompt = model.encode_prompt([""])
    z = train.vae_latents(model.vae, lq)
    pred = train.unet_pred(model, z, prompt)
    assert train.decode(model, z, pred).shape == (1, 3, 64, 64)
