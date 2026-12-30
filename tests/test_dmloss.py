"""Distribution matching (segesr/dmloss.py, train.py --lambda_dm, roadmap: binary-dmloss): the LoRA of the fake
score changes nothing at the start and only while switched on, the gradient on the outputs is (x0_fake - x0_real) /
mean|x0 - x0_real| / N, the fake step trains the LoRA only, the state round-trips, old runs resume with the loss off."""

import json

import pytest
import torch

import train
from segesr.dmloss import DistributionMatching, to_device

diffusers = pytest.importorskip("diffusers")


def tiny_unet():
    torch.manual_seed(0)
    return diffusers.UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(8, 16),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8, attention_head_dim=2, norm_num_groups=4)


def make_dm(**kw):
    ac = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2, 0)
    return DistributionMatching(tiny_unet(), ac, "cpu", **kw)


PROMPT = torch.zeros(1, 3, 8)


def perturb(dm):
    with torch.no_grad():
        for p in dm.params[1::2]:   # the up weights: the fake score differs from the real one
            p.normal_(0, 0.05)


def test_lora_is_zero_at_start_and_only_on_while_switched():
    dm = make_dm()
    x, t = torch.randn(2, 4, 8, 8), torch.tensor([10, 500])
    assert torch.equal(dm.eps(x, t, PROMPT, True), dm.eps(x, t, PROMPT, False))
    # 4 transformer blocks (down 1, mid 1, up 2) x 2 attentions x 4 projections, 2 LoRA weights each
    assert len(dm.params) == 4 * 2 * 4 * 2
    perturb(dm)
    assert not torch.allclose(dm.eps(x, t, PROMPT, True), dm.eps(x, t, PROMPT, False))
    assert not dm.flag.on


def test_gradient_on_the_outputs():
    dm = make_dm()
    x0 = torch.randn(2, 4, 8, 8, requires_grad=True)
    dm.loss(x0, PROMPT).backward()
    assert x0.grad.abs().max() == 0   # equal scores: nothing to match

    perturb(dm)
    x0.grad = None
    torch.manual_seed(3)
    dm.loss(x0, PROMPT).backward()
    torch.manual_seed(3)
    g = dm.gradient(x0.detach(), PROMPT)
    assert g.abs().max() > 0 and torch.allclose(x0.grad, g / x0.numel(), atol=1e-7)


def test_fake_step_trains_the_lora_only():
    dm = make_dm(lr=1e-2)
    base = {n: p.detach().clone() for n, p in dm.unet.named_parameters() if not n.endswith(("down.weight", "up.weight"))}
    torch.manual_seed(0)
    dm.loss(torch.randn(1, 4, 8, 8), PROMPT)
    before = [p.detach().clone() for p in dm.params]
    losses = [dm.update_fake(PROMPT) for _ in range(5)]
    assert all(torch.isfinite(torch.tensor(losses)))
    assert any(not torch.equal(a, b) for a, b in zip(before, dm.params))
    assert all(torch.equal(p, base[n]) for n, p in dm.unet.named_parameters() if n in base)


def test_state_round_trip():
    a, b = make_dm(), make_dm()
    perturb(a)
    torch.manual_seed(0)
    a.loss(torch.randn(1, 4, 8, 8), PROMPT)
    a.update_fake(PROMPT)
    b.load_state_dict(a.state_dict())
    assert all(torch.equal(p, q) for p, q in zip(a.params, b.params))


def test_old_runs_resume_with_the_loss_off(tmp_path):
    args = train.parse_args(["--output_dir", str(tmp_path)])
    assert args.lambda_dm == 0.0 and {"lambda_dm", "dm_rank", "dm_lr"} <= set(train.FIXED_ARGS)
    old = {k: getattr(args, k) for k in train.FIXED_ARGS if k not in ("lambda_dm", "dm_rank", "dm_lr")}
    (tmp_path / "config.json").write_text(json.dumps(old))
    train.check_config(tmp_path, args)
    args.lambda_dm = 1.0
    with pytest.raises(SystemExit):
        train.check_config(tmp_path, args)


def test_to_device_keeps_values_and_identity():
    t = torch.randn(3, 4)
    assert to_device(t, "cpu") is t
    assert torch.equal(to_device(t, torch.device("cpu")), t)
    if torch.cuda.device_count() >= 2:   # between two GPUs: through the CPU, exact
        a = torch.randn(2, 4, 8, 8, device="cuda:0")
        assert torch.equal(to_device(a, "cuda:1").cpu(), a.cpu())
