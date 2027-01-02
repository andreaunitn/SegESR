"""Adversarial loss (segesr/ganloss.py, train.py --lambda_gan, roadmap: binary-gan): the student loss reaches the
images, the discriminator step trains the heads only, the state round-trips, the crops of the ground truth follow
those of the LPIPS, the flag needs the LPIPS crop."""

import pytest
import torch

import train

transformers = pytest.importorskip("transformers")
from segesr.ganloss import Adversarial  # noqa: E402


@pytest.fixture
def backbone(tmp_path):
    torch.manual_seed(0)
    cfg = transformers.Dinov2Config(hidden_size=16, num_hidden_layers=12, num_attention_heads=2, intermediate_size=32,
                                    patch_size=14, image_size=224)
    transformers.Dinov2Model(cfg).save_pretrained(tmp_path / "dino")
    return str(tmp_path / "dino")


def test_student_loss_reaches_the_images_and_update_trains_the_heads(backbone):
    gan = Adversarial(backbone, device="cpu")
    fake = (torch.rand(1, 3, 64, 64) * 2 - 1).requires_grad_(True)
    real = torch.rand(1, 3, 64, 64) * 2 - 1
    loss = gan.loss(fake, real)
    assert loss.ndim == 0
    loss.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert all(p.grad is None for p in gan.backbone.parameters())
    heads = [p.detach().clone() for p in gan.params]
    backbone_before = [p.detach().clone() for p in gan.backbone.parameters()]
    d = gan.update()
    assert d > 0 and gan.last is None
    assert any(not torch.equal(a, p) for a, p in zip(heads, gan.params))
    assert all(torch.equal(a, p) for a, p in zip(backbone_before, gan.backbone.parameters()))


def test_state_round_trip(backbone):
    a, b = Adversarial(backbone, device="cpu"), Adversarial(backbone, device="cpu")
    a.loss(torch.zeros(1, 3, 32, 32), torch.ones(1, 3, 32, 32))
    a.update()
    b.load_state_dict(a.state_dict())
    x = torch.rand(1, 3, 32, 32)
    assert all(torch.allclose(p, q) for p, q in zip(a.logits(x), b.logits(x)))


def test_random_crop_reports_its_origin():
    torch.manual_seed(0)
    z = torch.arange(64.0).view(1, 1, 8, 8)
    origin = []
    (c,) = train.random_crop(4, z, origin=origin)
    i, j = origin[0]
    assert torch.equal(c, z[..., i:i + 4, j:j + 4])
    origin = []
    assert train.random_crop(0, z, origin=origin)[0] is z and origin == [None]


def test_gan_needs_the_lpips_crop():
    with pytest.raises(SystemExit):
        train.parse_args(["--output_dir", "x", "--lambda_gan", "0.1", "--lambda_lpips", "1"])
    args = train.parse_args(["--output_dir", "x", "--lambda_gan", "0.1", "--lambda_lpips", "1", "--lpips_crop", "32"])
    assert args.lambda_gan == 0.1 and args.gan_lr == 1e-4 and args.gan_real == "gt" and args.gan_size == 224
    with pytest.raises(SystemExit):
        train.parse_args(["--output_dir", "x", "--gan_size", "250"])


def test_size_sets_the_patch_grid(backbone):
    gan = Adversarial(backbone, device="cpu", size=448)
    assert [tuple(d.shape[-2:]) for d in gan.logits(torch.zeros(1, 3, 64, 64))] == [(32, 32)] * 4
