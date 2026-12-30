"""
CPU tests of the SAM 2 branches for one-step models (segesr/onestep/sam_branches.py) on a tiny diffusers UNet,
and of the training data of train.py:
the model starts exactly as the base model, the zero-initialized parts learn first, tiles read their part of the
SAM 2 inputs, and the branches are saved and loaded.

Run with: pytest tests/test_onestep_sam.py
"""

import pytest
import torch
from diffusers import UNet2DConditionModel

from segesr.onestep.sam_branches import (
    SAM_IMAGE_DIM, SamBranches, aggregate_masks, crop_region, load_branches, save_branches, transformer_names,
)

TEXT_DIM = 32

def make_unet():
    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=16, block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=TEXT_DIM,
        attention_head_dim=8, norm_num_groups=8,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
    )

def sam_inputs(batch=2, masks=(3, 7)):
    img = torch.randn(batch, SAM_IMAGE_DIM, 32, 32)
    seg = torch.zeros(batch, max(masks), 256, 256)
    for i, n in enumerate(masks[:batch]):
        seg[i, :n] = torch.randn(n, 256, 256) * 5
    return img, seg

def run(unet, branches=None, img=None, seg=None, region=None, latents=None):
    torch.manual_seed(1)
    latents = torch.randn(2, 4, 16, 16) if latents is None else latents
    text = torch.randn(latents.shape[0], 7, TEXT_DIM).to(latents.dtype)
    t = torch.tensor([1] * latents.shape[0])
    if branches is None:
        return unet(latents, t, encoder_hidden_states=text).sample
    with branches.condition(img, seg, region):
        return unet(latents, t, encoder_hidden_states=text).sample

@pytest.mark.parametrize("use_image, use_mask", [(True, True), (True, False), (False, True)])
def test_branches_start_as_the_base_model(use_image, use_mask):
    unet = make_unet().eval()
    with torch.no_grad():
        base = run(unet)
        branches = SamBranches(unet, use_image=use_image, use_mask=use_mask)
        branches.attach(unet)
        img, seg = sam_inputs()
        assert torch.equal(run(unet, branches, img, seg), base)
        branches.detach()
        assert torch.equal(run(unet), base)

def test_one_branch_per_transformer():
    unet = make_unet()
    branches = SamBranches(unet)
    # One down, one mid and two up transformers (SD 2.1 has 16)
    assert branches.targets == transformer_names(unet) and len(branches.targets) == 4
    assert len(branches.image_attentions) == len(branches.image_out) == len(branches.mask_modulations) == 4

def test_zero_initialized_parts_learn_first():
    unet = make_unet()
    unet.requires_grad_(False)
    branches = SamBranches(unet)
    branches.attach(unet)
    img, seg = sam_inputs()
    run(unet, branches, img, seg).square().mean().backward()

    def grad_norm(modules):
        return sum(p.grad.abs().sum() for p in modules.parameters() if p.grad is not None)

    assert grad_norm(branches.image_out) > 0
    assert sum(m.to_gamma.weight.grad.abs().sum() + m.to_beta.weight.grad.abs().sum() for m in branches.mask_modulations) > 0
    # Behind a zero conv, SICA gets no gradient until the conv moves (as the ControlNet copy behind its zero convs)
    assert grad_norm(branches.image_attentions) == 0
    assert all(p.grad is None for p in unet.parameters())

    for conv in branches.image_out:
        torch.nn.init.normal_(conv.weight, std=0.01)
    branches.zero_grad()
    run(unet, branches, img, seg).square().mean().backward()
    assert grad_norm(branches.image_attentions) > 0

def test_branches_change_the_output_once_trained():
    unet = make_unet().eval()
    branches = SamBranches(unet)
    branches.attach(unet)
    img, seg = sam_inputs()
    with torch.no_grad():
        base = run(unet, branches, img, seg)
        for p in list(branches.image_out.parameters()) + [m.to_gamma.weight for m in branches.mask_modulations]:
            torch.nn.init.normal_(p, std=0.01)
        changed = run(unet, branches, img, seg)
        other_img, other_seg = sam_inputs(masks=(5, 2))
        assert not torch.allclose(changed, base)
        assert not torch.allclose(run(unet, branches, other_img, other_seg), changed)

def test_unet_outside_the_condition_is_an_error():
    unet = make_unet()
    branches = SamBranches(unet)
    branches.attach(unet)
    with pytest.raises(RuntimeError, match="condition"):
        run(unet)
    with pytest.raises(RuntimeError, match="already attached"):
        branches.attach(unet)

def test_missing_inputs_are_an_error():
    branches = SamBranches(make_unet(), use_image=True, use_mask=False)
    img, _ = sam_inputs()
    with pytest.raises(ValueError, match="image embeddings"):
        with branches.condition(None, None):
            pass
    with branches.condition(img, None):   # the mask logits are not needed without the SMCA
        pass

def test_crop_region():
    maps = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).view(2, 3, 8, 8)
    assert torch.allclose(crop_region(maps, (0.0, 1.0, 0.0, 1.0)), maps)
    assert torch.allclose(crop_region(maps, (0.0, 0.5, 0.5, 1.0)), maps[..., :4, 4:])
    assert crop_region(maps, (0.25, 0.375, 0.0, 0.0625)).shape[-2:] == (1, 1)

def test_aggregate_masks_ignores_padding():
    seg = torch.zeros(2, 3, 256, 256)
    seg[0, 0] = -2.0
    seg[0, 1, :128] = 4.0
    aggregated = aggregate_masks(seg)
    assert aggregated.shape == (2, 256, 256)
    assert torch.allclose(aggregated[0, :120], torch.full((120, 256), 4.0))
    assert torch.allclose(aggregated[0, 136:], torch.zeros(120, 256))   # the maximum over the two masks
    assert torch.equal(aggregated[1], torch.zeros(256, 256))   # no masks: all zeros

def test_a_tile_reads_its_part_of_the_sam_inputs():
    """A tile covering the top-left quarter reads the SAM 2 inputs of the whole image cropped there."""

    branches = SamBranches(make_unet())
    img, seg = sam_inputs()
    with branches.condition(img, seg, region=(0.0, 0.5, 0.0, 0.5)):
        assert torch.allclose(branches._tokens, img[..., :16, :16].flatten(2).transpose(1, 2))
        assert torch.allclose(branches._mask_map, aggregate_masks(seg)[:, :128, :128])
    assert branches._tokens is None and branches._mask_map is None

def test_save_and_load(tmp_path):
    unet = make_unet().eval()
    branches = SamBranches(unet)
    with torch.no_grad():
        for p in branches.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    path = tmp_path / "sam_branches.pt"
    save_branches(branches, path)
    loaded = load_branches(path, unet)
    assert loaded.config() == branches.config()
    for (name, a), (_, b) in zip(branches.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), name

    img, seg = sam_inputs()
    branches.attach(unet)
    with torch.no_grad():
        expected = run(unet, branches, img, seg)
    branches.detach()
    loaded.attach(unet)
    with torch.no_grad():
        assert torch.equal(run(unet, loaded, img, seg), expected)

def test_classifier_free_guidance_batch():
    """With a doubled UNet batch (CFG), the SAM 2 inputs of one image serve both halves."""

    unet = make_unet().eval()
    branches = SamBranches(unet)
    branches.attach(unet)
    img, seg = sam_inputs(batch=1, masks=(4,))
    with torch.no_grad():
        out = run(unet, branches, img, seg, latents=torch.randn(2, 4, 16, 16))
    assert out.shape == (2, 4, 16, 16)

def test_low_precision_unet():
    """The branches stay in float32 on a UNet in a lower precision (fp16 at inference) and start as the base model."""

    unet = make_unet().eval().to(torch.bfloat16)
    latents = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        base = run(unet, latents=latents)
        branches = SamBranches(unet)
        branches.attach(unet)
        img, seg = sam_inputs()
        out = run(unet, branches, img, seg, latents=latents)
    assert out.dtype == torch.bfloat16 and torch.equal(out, base)

def test_tile_starts():
    from segesr.onestep.sam_branches import tile_starts

    assert tile_starts(96, 96, 32) == [0]
    assert tile_starts(160, 96, 32) == [0, 64]
    for size in (97, 150, 300, 513):
        starts = tile_starts(size, 96, 32)
        assert starts[0] == 0 and starts[-1] == size - 96
        assert all(b - a <= 96 for a, b in zip(starts, starts[1:]))   # the tiles cover the whole side

def test_training_data(tmp_path):
    """The paired training set and its batches, with a variable number of masks."""

    import numpy as np
    from PIL import Image
    from train import PairedSet, collate, parse_args, stems

    for d in ("gt", "sr_bicubic", "tag", "sam_embeds", "seg_embeds"):
        (tmp_path / d).mkdir()
    for i, masks in enumerate((2, 5)):
        name = f"{i:07d}"
        for d in ("gt", "sr_bicubic"):
            Image.fromarray(np.full((64, 64, 3), 40 * i, dtype=np.uint8)).save(tmp_path / d / f"{name}.png")
        (tmp_path / "tag" / f"{name}.txt").write_text("cat, sofa,\n")
        torch.save(torch.randn(1, SAM_IMAGE_DIM, 32, 32), tmp_path / "sam_embeds" / f"{name}.pt")
        torch.save(torch.randn(masks, 1, 256, 256), tmp_path / "seg_embeds" / f"{name}.pt")

    names = stems(tmp_path)
    assert names == ["0000000", "0000001"]
    data = PairedSet(tmp_path, names)
    batch = collate([data[0], data[1]])
    assert batch["gt"].shape == batch["lq"].shape == (2, 3, 64, 64)
    assert batch["gt"].min() >= -1 and batch["gt"].max() <= 1
    assert batch["sam_img"].shape == (2, SAM_IMAGE_DIM, 32, 32)
    assert batch["sam_seg"].shape == (2, 5, 256, 256)
    assert torch.equal(batch["sam_seg"][0, 2:], torch.zeros(3, 256, 256))   # padding
    assert batch["tag"] == ["cat, sofa,", "cat, sofa,"]

    (tmp_path / "tag" / "0000001.txt").unlink()
    with pytest.raises(SystemExit, match="lack a file"):
        stems(tmp_path)

    assert parse_args(["--output_dir", "x"]).mode == "branches"
    with pytest.raises(SystemExit):
        parse_args(["--output_dir", "x", "--no_image", "--no_mask"])
    with pytest.raises(SystemExit):
        parse_args(["--output_dir", "x", "--mode", "lora", "--no_mask"])

def test_zero_initialized_convs_get_their_own_learning_rate():
    from train import is_zero_init, parameter_groups, parse_args

    branches = SamBranches(make_unet())
    args = parse_args(["--output_dir", "x", "--lr", "5e-5", "--zero_init_lr", "1e-5"])
    groups = parameter_groups(branches, list(branches.parameters()), args)
    assert [g["lr"] for g in groups] == [5e-5, 1e-5]
    zero = {id(p) for p in groups[1]["params"]}
    for name, p in branches.named_parameters():
        assert (id(p) in zero) == is_zero_init(name), name
        if is_zero_init(name):   # exactly the parameters that start at zero
            assert torch.count_nonzero(p) == 0, name
    expected = {id(p) for m in branches.image_out for p in m.parameters()}
    expected |= {id(p) for m in branches.mask_modulations for p in [*m.to_gamma.parameters(), *m.to_beta.parameters()]}
    assert zero == expected
    assert sum(len(g["params"]) for g in groups) == len(list(branches.parameters()))

def test_branch_change_is_measured_per_block():
    unet = make_unet().eval()
    branches = SamBranches(unet)
    branches.attach(unet)
    img, seg = sam_inputs()
    with torch.no_grad():
        branches.changes = []
        run(unet, branches, img, seg)
        assert branches.changes == [0.0] * 4   # the branches start at zero
        for p in branches.image_out.parameters():
            torch.nn.init.normal_(p, std=0.01)
        branches.changes = []
        run(unet, branches, img, seg)
        assert len(branches.changes) == 4 and all(c > 0 for c in branches.changes)
        branches.changes = None
        run(unet, branches, img, seg)   # not measured by default

def test_resume_accepts_settings_added_later(tmp_path):
    import json
    from train import FIXED_ARGS, check_config, parse_args

    args = parse_args(["--output_dir", str(tmp_path)])
    old = {k: getattr(args, k) for k in FIXED_ARGS if k != "warmup_steps"}   # a run started before --warmup_steps
    (tmp_path / "config.json").write_text(json.dumps(old))
    check_config(tmp_path, args)
    with pytest.raises(SystemExit):
        check_config(tmp_path, parse_args(["--output_dir", str(tmp_path), "--warmup_steps", "250"]))

def test_disabling_a_branch_at_inference():
    from test import disable_branches

    unet = make_unet().eval()
    branches = SamBranches(unet)
    branches.attach(unet)
    img, seg = sam_inputs()
    with torch.no_grad():
        for p in list(branches.image_out.parameters()) + [m.to_gamma.weight for m in branches.mask_modulations]:
            torch.nn.init.normal_(p, std=0.01)
        trained = {k: v.clone() for k, v in branches.state_dict().items()}
        for m in branches.mask_modulations:   # the reference: the same branches with the SMCA at zero
            m.to_gamma.weight.zero_()
        image_only = run(unet, branches, img, seg)
        branches.load_state_dict(trained)
        disable_branches(branches, ["mask"])
        assert torch.equal(run(unet, branches, img, seg), image_only)
    with pytest.raises(SystemExit):
        disable_branches(branches, ["image"])   # nothing left

def test_mask_modulation_on_the_coarse_blocks_only(tmp_path):
    unet = make_unet().eval()
    branches = SamBranches(unet, use_image=False, mask_min_channels=64)
    # The tiny UNet has transformers with 32 channels (down, up) and 64 (mid): only the mid one gets the SMCA
    channels = [dict(unet.named_modules())[name].config.in_channels for name in branches.targets]
    assert branches.mask_blocks == [i for i, c in enumerate(channels) if c == 64] and len(branches.mask_blocks) == 1
    assert all(isinstance(m, torch.nn.Identity) == (i not in branches.mask_blocks)
               for i, m in enumerate(branches.mask_modulations))
    with pytest.raises(ValueError):
        SamBranches(unet, mask_min_channels=128)

    img, seg = sam_inputs()
    with torch.no_grad():
        base = run(unet)
        branches.attach(unet)
        assert torch.equal(run(unet, branches, img, seg), base)   # starts as the base model
        for p in branches.parameters():
            p.add_(torch.randn_like(p) * 0.01)
        trained = run(unet, branches, img, seg)
        assert not torch.equal(trained, base)
        branches.detach()
    path = tmp_path / "sam_branches.pt"
    save_branches(branches, path)
    loaded = load_branches(path, unet)
    assert loaded.config() == branches.config() and loaded.mask_blocks == branches.mask_blocks
    loaded.attach(unet)
    with torch.no_grad():
        assert torch.equal(run(unet, loaded, img, seg), trained)

def test_mask_modulation_without_beta():
    unet = make_unet().eval()
    branches = SamBranches(unet, use_image=False, mask_beta=False)
    assert all(m.to_beta is None for m in branches.mask_modulations)
    img, seg = sam_inputs()
    with torch.no_grad():
        base = run(unet)
        branches.attach(unet)
        assert torch.equal(run(unet, branches, img, seg), base)
        for m in branches.mask_modulations:
            torch.nn.init.normal_(m.to_gamma.weight, std=0.01)
        assert not torch.equal(run(unet, branches, img, seg), base)

def test_checkpoints_saved_before_the_mask_options_load(tmp_path):
    unet = make_unet().eval()
    branches = SamBranches(unet)
    config = branches.config()
    del config["mask_min_channels"], config["mask_beta"]
    path = tmp_path / "old.pt"
    torch.save({"config": config, "state_dict": branches.state_dict()}, path)
    loaded = load_branches(path, unet)
    assert loaded.mask_blocks == list(range(len(loaded.targets))) and loaded.mask_beta

def test_mask_options_need_the_mask_branch(tmp_path):
    from train import parse_args

    for flags in (["--no_mask", "--no_mask_beta"], ["--no_mask", "--mask_min_channels", "1280"], ["--mode", "lora", "--no_mask_beta"]):
        with pytest.raises(SystemExit):
            parse_args(["--output_dir", str(tmp_path)] + flags)
    args = parse_args(["--output_dir", str(tmp_path), "--mask_min_channels", "1280", "--no_mask_beta"])
    assert args.mask_min_channels == 1280 and args.no_mask_beta
