import torch
import torch.nn as nn

from binary.quick_tests import sensitivity as bs
from segesr import binary as sb


def test_binarize_values_and_straight_through_gradient():
    w = torch.tensor([[0.5, -1.5], [2.0, -2.0]], requires_grad=True)
    wb = sb.binarize(w)
    assert torch.allclose(wb, torch.tensor([[1.0, -1.0], [2.0, -2.0]]))
    wb.sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_groups():
    assert sb.position_group("down_blocks.2.resnets.0.conv1.base_layer") == "down2"
    assert sb.position_group("mid_block.attentions.0.proj_in") == "mid"
    assert sb.position_group("up_blocks.3.upsamplers.0.conv") == "up3"
    assert sb.type_group("up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.base_layer") == "attn2"
    assert sb.type_group("down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj.base_layer") == "ff"
    assert sb.type_group("down_blocks.0.attentions.1.proj_out.base_layer") == "ff"
    assert sb.type_group("down_blocks.1.resnets.0.time_emb_proj") == "res"
    assert sb.type_group("down_blocks.0.downsamplers.0.conv.base_layer") == "res"


def test_transformer_groups():   # TinySR: the blocks of the MMDiT, self-attention and feed-forward
    assert sb.position_group("transformer_blocks.7.attn.to_q") == "block7"
    assert sb.type_group("transformer_blocks.7.attn.to_out.0") == "attn1"
    assert sb.type_group("transformer_blocks.11.ff.net.2") == "ff"
    assert sb.position_group("transformer_blocks.0.norm1.linear") is None   # adaptive norm: not binarized
    sel = sb.selector(keep_fp=["block0", "block11"])
    assert sel("transformer_blocks.5.ff.net.0.proj") and not sel("transformer_blocks.11.attn.to_k")
    net = nn.Module()
    net.pos_embed, net.proj_out = nn.Module(), nn.Linear(4, 4)
    net.pos_embed.proj = nn.Conv2d(4, 4, 2)
    net.transformer_blocks = nn.ModuleList([nn.Module()])
    net.transformer_blocks[0].ff = nn.Module()
    net.transformer_blocks[0].ff.net = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Linear(4, 4)])
    assert [n for n, _ in sb.binarizable(net)] == ["transformer_blocks.0.ff.net.2"]


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 4, 3, padding=1)
        self.down_blocks = nn.ModuleList([nn.Module()])
        self.down_blocks[0].resnets = nn.ModuleList([nn.Module()])
        self.down_blocks[0].resnets[0].conv1 = nn.Conv2d(4, 4, 3, padding=1)
        self.up_blocks = nn.ModuleList([nn.Module()])
        self.up_blocks[0].resnets = nn.ModuleList([nn.Module()])
        self.up_blocks[0].resnets[0].time_emb_proj = nn.Linear(4, 4)

    def forward(self, x):
        h = self.down_blocks[0].resnets[0].conv1(self.conv_in(x))
        return self.up_blocks[0].resnets[0].time_emb_proj(h.mean(dim=(2, 3)))


def test_binarize_layers_and_teacher_switch():
    torch.manual_seed(0)
    net = Tiny()
    x = torch.randn(2, 3, 8, 8)
    ref = net(x)
    sizes = sb.group_sizes(net)
    assert sizes["down0"] == 4 * 4 * 9 and sizes["up0"] == 16 and sizes["all"] == 4 * 4 * 9 + 16
    params, names = sb.binarize_layers(net, bs.config_selector("down0"))
    assert names == ["down_blocks.0.resnets.0.conv1"]
    out = net(x)
    assert not torch.allclose(out, ref)
    sb.Switch.teacher = True
    net.down_blocks[0].resnets[0].conv1.w0 = net.down_blocks[0].resnets[0].conv1.w0.float()
    assert torch.allclose(net(x), ref, atol=1e-3)  # w0 is kept in fp16
    sb.Switch.teacher = False
    out.sum().backward()
    assert params[0].grad is not None


def test_concentration_rule():
    sizes = {"a": 10, "b": 10, "c": 80}
    hit = bs.concentration({"a": 0.6, "b": 0.1, "c": 0.3}, sizes, ["a", "b", "c"])
    assert hit["groups"] == ["a"] and hit["param_share"] == 0.1 and hit["pass"]
    spread = bs.concentration({"a": 0.1, "b": 0.1, "c": 0.8}, sizes, ["a", "b", "c"])
    assert spread["groups"] == ["c"] and not spread["pass"]


def test_hf_energy_flat_and_textured():
    flat = torch.zeros(1, 3, 32, 32)
    noise = torch.rand(1, 3, 32, 32) * 2 - 1
    assert bs.hf_energy(flat).item() == 0
    assert bs.hf_energy(noise).item() > 0


def test_selector_keeps_groups_in_full_precision():
    sel = sb.selector(keep_fp=["attn2", "up1"])
    assert sel("down_blocks.0.resnets.0.conv1")
    assert not sel("down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q")
    assert not sel("up_blocks.1.resnets.0.conv1")
    only = sb.selector(binary=["mid"])
    assert only("mid_block.resnets.0.conv1") and not only("up_blocks.0.resnets.0.conv1")


def test_pack_roundtrip_is_the_binarized_weight():
    torch.manual_seed(0)
    net = Tiny()
    names = [n for n, _ in sb.binarizable(net)]
    ckpt = sb.pack(net, names)
    conv = net.down_blocks[0].resnets[0].conv1
    expected = sb.binarize(conv.weight.detach())
    assert ckpt["layers"]["down_blocks.0.resnets.0.conv1"]["bits"].numel() == (4 * 4 * 9 + 7) // 8
    assert sb.load_packed(net, ckpt) == len(names)
    assert torch.allclose(conv.weight, expected, atol=1e-3)   # alpha is stored in fp16


def test_fixed_signs_train_only_alpha_and_pack_it():
    torch.manual_seed(0)
    net = Tiny()
    x = torch.randn(2, 3, 8, 8)
    conv = net.down_blocks[0].resnets[0].conv1
    w = conv.weight.detach().clone()
    params, names = sb.binarize_layers(net, sb.selector(binary=["down0"]), fixed_signs=True)
    assert params == [conv.alpha] and conv.alpha.shape == (4, 1, 1, 1)
    net(x).sum().backward()
    assert conv.alpha.grad is not None and conv.weight.grad is None
    with torch.no_grad():
        conv.alpha.mul_(2)
    ckpt = sb.pack(net, names)
    fresh = Tiny()
    sb.load_packed(fresh, ckpt)
    expected = 2 * sb.alpha_of(w) * sb.signs(w)
    assert torch.allclose(fresh.down_blocks[0].resnets[0].conv1.weight, expected, atol=1e-3)


def test_checkpoint_modules_same_output_and_gradients():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 3, 3, padding=1))
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    net(x).square().sum().backward()
    ref_out, ref_gx = net(x).detach(), x.grad.clone()
    x.grad = None
    sb.checkpoint_modules([net[0], net[2]])
    out = net(x)
    out.square().sum().backward()
    assert torch.allclose(out, ref_out) and torch.allclose(x.grad, ref_gx)
    with torch.no_grad():
        assert torch.allclose(net(x), ref_out)


def test_random_crop_same_square_and_config_compat(tmp_path):
    import json
    import train
    a = torch.arange(2 * 4 * 8 * 8.).view(2, 4, 8, 8)
    b, c = a + 1000, a + 2000
    ca, cb, cc = train.random_crop(3, a, b, c)
    assert ca.shape == (2, 4, 3, 3) and torch.equal(cb, ca + 1000) and torch.equal(cc, ca + 2000)
    assert train.random_crop(0, a)[0] is a and train.random_crop(8, a)[0] is a
    args = train.parse_args(["--output_dir", str(tmp_path)])
    old = {k: getattr(args, k) for k in train.FIXED_ARGS if k != "lpips_crop"}
    (tmp_path / "config.json").write_text(json.dumps(old))
    train.check_config(tmp_path, args)
    args.lpips_crop = 32
    try:
        train.check_config(tmp_path, args)
        assert False, "a changed lpips_crop must be refused"
    except SystemExit:
        pass
