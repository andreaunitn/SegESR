"""
Tests for the LR guidance branch (segesr/onestep/guide_branch.py) on a small UNet.

Run with: pytest tests/test_guide_branch.py
"""

import pytest
import torch
from diffusers import UNet2DConditionModel

from segesr.onestep.guide_branch import GuideBranch, unet_level
from segesr.onestep.sam_branches import crop_region, load_branches, save_branches

TEXT_DIM = 32

def make_unet():
    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=16, block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=TEXT_DIM,
        attention_head_dim=8, norm_num_groups=8,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
    )

def lr_image(batch=2, size=128):
    torch.manual_seed(2)
    return torch.rand(batch, 3, size, size) * 2 - 1

def run(unet, branch=None, maps=None, region=None, latents=None):
    torch.manual_seed(1)
    latents = torch.randn(2, 4, 16, 16) if latents is None else latents
    text = torch.randn(latents.shape[0], 7, TEXT_DIM).to(latents.dtype)
    t = torch.tensor([1] * latents.shape[0])
    if branch is None:
        return unet(latents, t, encoder_hidden_states=text).sample
    with branch.condition(maps, region):
        return unet(latents, t, encoder_hidden_states=text).sample

def test_levels_of_the_sd21_transformers():
    names = ([f"down_blocks.{i}.attentions.{j}" for i in range(3) for j in range(2)] + ["mid_block.attentions.0"]
             + [f"up_blocks.{i}.attentions.{j}" for i in range(1, 4) for j in range(3)])
    assert [unet_level(n, 4, 4) for n in names] == [0, 0, 1, 1, 2, 2, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0]

def test_pyramid_resolutions():
    unet = make_unet()
    branch = GuideBranch(unet)
    maps = branch.encode(lr_image(size=128))
    assert [tuple(m.shape[-2:]) for m in maps] == [(16, 16), (8, 8)]
    # A size that is not a multiple of 8 is padded
    assert tuple(branch.encode(lr_image(batch=1, size=100))[0].shape[-2:]) == (13, 13)

def test_the_branch_starts_as_the_base_model():
    unet = make_unet().eval()
    with torch.no_grad():
        base = run(unet)
        branch = GuideBranch(unet)
        branch.attach(unet)
        assert torch.equal(run(unet, branch, branch.encode(lr_image())), base)
        branch.detach()
        assert torch.equal(run(unet), base)

def test_the_encoder_learns_through_the_unet():
    unet = make_unet()
    unet.requires_grad_(False)
    branch = GuideBranch(unet)
    branch.attach(unet)
    optimizer = torch.optim.SGD(branch.parameters(), lr=0.1)
    for _ in range(2):   # the first step moves the zero projections, the second reaches the encoder through them
        optimizer.zero_grad()
        run(unet, branch, branch.encode(lr_image())).square().mean().backward()
        optimizer.step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.encoder.parameters())
    with torch.no_grad():
        guided = run(unet, branch, branch.encode(lr_image()))
        branch.detach()
        assert not torch.allclose(guided, run(unet))

def test_unet_outside_the_condition_is_an_error():
    unet = make_unet()
    branch = GuideBranch(unet)
    branch.attach(unet)
    with pytest.raises(RuntimeError):
        run(unet)

def test_a_tile_reads_its_part_of_the_pyramid():
    unet = make_unet()
    branch = GuideBranch(unet)
    maps = branch.encode(lr_image())
    region = (0.0, 0.5, 0.5, 1.0)
    with branch.condition(maps, region):
        assert torch.allclose(branch._maps[0], maps[0][:, :, :8, 8:], atol=1e-6)
        assert torch.allclose(branch._maps[1], crop_region(maps[1], region))

def test_save_and_load(tmp_path):
    unet = make_unet().eval()
    branch = GuideBranch(unet)
    with torch.no_grad():
        for conv in branch.guide_out:
            conv.weight.normal_(std=0.1)
    branch.attach(unet)
    with torch.no_grad():
        expected = run(unet, branch, branch.encode(lr_image()))
    branch.detach()
    save_branches(branch, tmp_path / "guide.pt")
    loaded = load_branches(tmp_path / "guide.pt", unet)
    assert isinstance(loaded, GuideBranch)
    loaded.attach(unet)
    with torch.no_grad():
        assert torch.allclose(run(unet, loaded, loaded.encode(lr_image())), expected)

def test_classifier_free_guidance_batch():
    unet = make_unet().eval()
    branch = GuideBranch(unet)
    with torch.no_grad():
        for conv in branch.guide_out:
            conv.weight.normal_(std=0.1)
    branch.attach(unet)
    maps = branch.encode(lr_image(batch=1))
    with torch.no_grad():
        out = run(unet, branch, maps, latents=torch.randn(2, 4, 16, 16))   # one image, two halves of the batch
    assert out.shape == (2, 4, 16, 16)

def test_zero_initialized_projections_get_their_own_learning_rate():
    from types import SimpleNamespace
    from train import parameter_groups

    branch = GuideBranch(make_unet())
    groups = parameter_groups(branch, list(branch.parameters()), SimpleNamespace(lr=5e-5, zero_init_lr=1e-5))
    zero = {id(p) for g in groups if g["lr"] == 1e-5 for p in g["params"]}
    assert zero == {id(p) for p in branch.guide_out.parameters()}

def test_guide_mode_needs_no_gradient_checkpointing():
    from train import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--output_dir", "x", "--mode", "guide"])
    assert parse_args(["--output_dir", "x", "--mode", "guide", "--no-gradient_checkpointing"]).mode == "guide"
    with pytest.raises(SystemExit):
        parse_args(["--output_dir", "x", "--mode", "guide", "--no-gradient_checkpointing", "--no_mask"])

def test_test_py_accepts_the_guide_branch():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("segesr_test_entry", pathlib.Path(__file__).parents[1] / "test.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    branch = GuideBranch(make_unet())
    entry.disable_branches(branch, None)
    entry.disable_branches(branch, [])
    with pytest.raises(SystemExit):
        entry.disable_branches(branch, ["image"])
