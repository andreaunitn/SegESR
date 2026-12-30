"""Feature distillation of train.py (--lambda_feat, roadmap: binary-featloss): the block outputs are recorded only
while asked, the loss is zero on equal features, does not depend on the scale of a block and gives gradients to the
student only; old runs resume with the loss off."""

import json

import pytest
import torch

import train

diffusers = pytest.importorskip("diffusers")


def tiny_unet():
    torch.manual_seed(0)
    return diffusers.UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(8, 16),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8, attention_head_dim=2, norm_num_groups=4)


def run(unet, x):
    return unet(x, 1, encoder_hidden_states=torch.zeros(1, 3, 8)).sample


def test_tap_records_every_block_only_while_recording():
    unet, x = tiny_unet(), torch.randn(1, 4, 8, 8)
    tap = train.FeatureTap(unet)
    run(unet, x)
    assert tap.feats == []
    with tap.record() as feats:
        run(unet, x)
    assert len(feats) == len(unet.down_blocks) + 1 + len(unet.up_blocks) == 5
    assert [f.shape[1] for f in feats] == [8, 16, 16, 16, 8]   # down: the hidden state, not the residuals
    run(unet, x)
    assert len(feats) == 5 and not tap.on


def test_loss_zero_on_equal_features_and_scale_free():
    torch.manual_seed(1)
    t = [torch.randn(1, 8, 4, 4), 100 * torch.randn(1, 16, 2, 2)]
    assert train.feature_loss([f.clone() for f in t], t) == 0
    noise = [0.1 * f for f in t]   # 10% error in each block, whatever its scale
    loss = train.feature_loss([f + n for f, n in zip(t, noise)], t)
    assert torch.isclose(loss, torch.tensor(0.01), rtol=1e-4)
    with pytest.raises(RuntimeError):
        train.feature_loss(t[:1], t)


def test_gradients_reach_the_student_only():
    student, teacher, x = tiny_unet(), tiny_unet(), torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.01 * torch.randn_like(p))
    tap_s, tap_t = train.FeatureTap(student), train.FeatureTap(teacher)
    with torch.no_grad(), tap_t.record() as ft:
        run(teacher, x)
    with tap_s.record() as fs:
        run(student, x)
    loss = train.feature_loss(fs, ft)
    loss.backward()
    assert loss > 0 and all(not f.requires_grad for f in ft)
    assert sum(p.grad.abs().sum() for p in student.parameters() if p.grad is not None) > 0


def test_old_runs_resume_with_the_loss_off(tmp_path):
    args = train.parse_args(["--output_dir", str(tmp_path)])
    assert args.lambda_feat == 0.0 and "lambda_feat" in train.FIXED_ARGS
    old = {k: getattr(args, k) for k in train.FIXED_ARGS if k != "lambda_feat"}
    (tmp_path / "config.json").write_text(json.dumps(old))
    train.check_config(tmp_path, args)
    args.lambda_feat = 1.0
    with pytest.raises(SystemExit):
        train.check_config(tmp_path, args)
