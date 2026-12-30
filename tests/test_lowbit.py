import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from segesr import binary as sb
from segesr import lowbit as lb


class Net(nn.Module):
    """One 1-bit and one 4- or 8-bit layer of each kind, with the names of the UNet."""

    def __init__(self):
        super().__init__()
        self.down_blocks, self.mid_block = nn.ModuleList([nn.Module()]), nn.Module()
        for block in (self.down_blocks[0], self.mid_block):
            block.resnets = nn.ModuleList([nn.Module()])
            block.resnets[0].conv1 = nn.Conv2d(6, 6, 3, padding=1)
            block.resnets[0].time_emb_proj = nn.Linear(6, 6)

    def forward(self, x):
        for block in (self.down_blocks[0], self.mid_block):
            r = block.resnets[0]
            x = x + r.time_emb_proj(r.conv1(x).movedim(1, -1)).movedim(-1, 1)
        return x


def checkpoint(net, x, bits):
    names = [n for n, _ in sb.binarizable(net)]
    binary = [n for n in names if n.startswith("mid")]
    out = {**sb.pack(net, binary), "inputs": {}, "weights": {}, "source": {"run": "r", "step": 3}}
    for n, m in sb.binarizable(net):
        lo, hi = torch.tensor(-2.0), torch.tensor(2.5)
        if n in binary:
            out["inputs"][n] = lb.pack_input(lo, hi, 8)
        else:
            s, w = torch.linspace(0.5, 2, 6), m.weight.detach()
            step = lb.weight_step(w * lb.along_inputs(s, w), bits)
            out["inputs"][n], out["weights"][n] = lb.pack_input(lo, hi, 8, s), lb.pack_weight(w, s, step, bits)
    return out


def training_form(net, ckpt):
    params, _ = sb.binarize_layers(net, lambda n: True)
    for m in net.modules():
        if hasattr(m, "w0"):
            m.w0 = m.w0.float()
    return params, lb.attach(net, ckpt)


@pytest.mark.parametrize("bits", [4, 8])
def test_codes_round_trip(bits):
    n = 2 ** (bits - 1) - 1
    codes = torch.randint(-n, n + 1, (3, 5, 1, 1)).float()   # an odd number of values
    entry = {"shape": [3, 5, 1, 1], "bits": bits, "codes": lb.pack_codes(codes, bits)}
    assert torch.equal(lb.unpack_codes(entry), codes)
    assert entry["codes"].numel() == (8 if bits == 4 else 15)


@pytest.mark.parametrize("bits", [4, 8])
def test_training_and_inference_forms_agree(bits, tmp_path):
    torch.manual_seed(0)
    net, x = Net(), torch.randn(2, 6, 8, 8)
    ref, ckpt = net(x).detach(), checkpoint(net, x, bits)
    torch.save(ckpt, tmp_path / "c.pt")
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    inference, train = copy.deepcopy(net), copy.deepcopy(net)
    sb.load_packed(inference, ckpt)
    handles = lb.load_lowbit(inference, ckpt)
    training_form(train, ckpt)
    out = train(x)
    assert len(handles) == 4
    # on average: alpha is stored in fp16, so a few inputs of the next layers round to the next value of the grid
    assert (out - inference(x)).abs().mean() < 1e-3 < 2e-2 < (out - ref).abs().mean()
    sb.Switch.teacher = True
    try:
        assert torch.allclose(train(x), ref, atol=2e-2)   # w0 goes through fp16
    finally:
        sb.Switch.teacher = False
    again = lb.pack_lowbit(train, ckpt["source"])
    assert again["inputs"].keys() == ckpt["inputs"].keys() and again["weights"].keys() == ckpt["weights"].keys()
    for n, e in ckpt["weights"].items():
        assert torch.equal(e["codes"], again["weights"][n]["codes"])
    for n, e in ckpt["inputs"].items():
        assert ("scale" in e) == ("scale" in again["inputs"][n]) == (n in ckpt["weights"])


def ste(v):
    return v + (v.round() - v).detach()


def test_input_gradients_are_those_of_the_straight_through_estimator():
    torch.manual_seed(0)
    x = (torch.randn(3, 5, 7, dtype=torch.float64) * 2).requires_grad_(True)
    s = torch.linspace(0.5, 2, 7, dtype=torch.float64)
    lo, hi = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (-1.0, 1.7))
    g, n = torch.randn(3, 5, 7, dtype=torch.float64), 15
    step = (hi - lo) / n
    v, zero = x / s / step, torch.round(-lo / step).detach()
    code = v.detach().round() + zero
    # clipped values sit on lo and hi, the others move with the step
    inside = ((v.detach().round() - v.detach()) * step + x / s)
    want = torch.where(code < 0, lo, torch.where(code > n, hi, inside)) * s
    expected = torch.autograd.grad((want * g).sum(), (x, lo, hi))
    got = torch.autograd.grad((lb.QuantInput.apply(x, s, lo, hi, 4) * g).sum(), (x, lo, hi))
    for a, b in zip(got, expected):
        assert torch.allclose(a, b, atol=1e-5)   # the function computes in fp32


def test_weight_gradients_are_those_of_the_straight_through_estimator():
    torch.manual_seed(0)
    w = torch.randn(4, 6, 3, 3, dtype=torch.float64, requires_grad=True)
    s = lb.along_inputs(torch.linspace(0.5, 2, 6, dtype=torch.float64), w)
    step = (lb.weight_step(w.detach() * s, 4) * 0.6).requires_grad_(True)   # small: some weights are clipped
    g, n = torch.randn_like(w), 7
    v = w * s / step
    inside = v.detach().round().abs() <= n
    want = torch.where(inside, ste(v), v.detach().sign() * n) * step / s
    assert 0 < inside.sum() < w.numel()
    expected = torch.autograd.grad((want * g).sum(), (w, step))
    got = torch.autograd.grad((lb.QuantWeight.apply(w, s, step, 4) * g).sum(), (w, step))
    for a, b in zip(got, expected):
        assert torch.allclose(a, b, atol=1e-9)


def test_a_few_steps_lower_the_loss():
    torch.manual_seed(0)
    net, x = Net(), torch.randn(4, 6, 8, 8)
    ref = net(x).detach()
    params, ranges = training_form(net, checkpoint(net, x, 4))
    assert len(params) == 4 and len(ranges) == 2 * 4 + 2
    opt = torch.optim.Adam(params + ranges, lr=2e-3)
    losses = []
    for _ in range(60):
        loss = (net(x) - ref).square().mean()
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params + ranges)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]


def test_shadow_weights_must_match_the_signs(tmp_path):
    torch.manual_seed(0)
    net = Net()
    ckpt = checkpoint(net, None, 8)
    shadows = [m.weight.detach().clone() * 1.5 for n, m in sb.binarizable(net) if n in ckpt["layers"]]
    torch.save({"step": 3, "shadow": shadows}, tmp_path / "state.pt")
    assert lb.load_shadows(net, ckpt, tmp_path / "state.pt") == 2
    assert torch.equal(net.mid_block.resnets[0].conv1.weight, shadows[0])
    shadows[1][0, 0] *= -1
    for step in (3, 4):   # a flipped sign, then another step
        torch.save({"step": step, "shadow": shadows}, tmp_path / "state.pt")
        with pytest.raises(SystemExit):
            lb.load_shadows(net, ckpt, tmp_path / "state.pt")


# ---------------------------------------------------------------- rotation of the inputs (roadmap: binary-rot-a4)

@pytest.mark.parametrize("channels", [64, 320, 640, 960, 1024, 1920])
def test_rotation_is_orthogonal_and_reproducible(channels):
    R = lb.rotation(channels, 0)
    assert torch.allclose(R @ R.T, torch.eye(channels), atol=1e-5)
    assert torch.equal(R, lb.rotation(channels, 0)) and not torch.equal(R, lb.rotation(channels, 1))


def rotated_entries(m, x, bits=4):
    """inputs and weights entries of a layer with scaling and rotation, from a few inputs."""
    from segesr.quant_calib import STRENGTHS, plan
    conv = isinstance(m, nn.Conv2d)
    sample = (x.movedim(1, -1) if conv else x).reshape(-1, x.shape[1] if conv else x.shape[-1])
    w, R = m.weight.detach().float(), lb.rotation(sample.shape[1], 0)
    _, _, w_eff, (s, _, lo, hi, _) = plan(w, sample, bits, bits, R, STRENGTHS)
    step = lb.weight_step(lb.rotate(w * lb.along_inputs(s, w), R, 1), bits)
    return lb.pack_input(lo, hi, bits, s, 0), lb.pack_weight(w, s, step, bits, R), w_eff


@pytest.mark.parametrize("conv", [True, False])
def test_rotated_layer_training_form_matches_inference_form(conv):
    torch.manual_seed(0)
    m = nn.Conv2d(64, 16, 3, padding=1) if conv else nn.Linear(64, 16)
    x = torch.randn(2, 64, 6, 6) if conv else torch.randn(3, 5, 64)
    (x[:, :2] if conv else x[..., :2]).mul_(30)   # a few channels with large values
    inputs, weights, w_eff = rotated_entries(m, x)
    w0 = m.weight.detach().clone()
    holder = nn.Module()
    holder.m = m
    hooks = lb.load_lowbit(holder, {"inputs": {"m": inputs}, "weights": {"m": weights}})
    assert torch.allclose(m.weight, w_eff, atol=1e-5)   # the stored codes give the weight the plan simulated
    y_inference = m(x).detach()
    for h in hooks:
        h.remove()
    m.weight.data.copy_(w0)
    low = lb.LowBit(m, inputs, weights)
    forward = (lambda a, w: F.conv2d(a, w, m.bias, padding=1)) if conv else (lambda a, w: F.linear(a, w, m.bias))
    m.weight.requires_grad_(True)
    y_training = forward(low.input(x), low.weight(m.weight))
    assert torch.allclose(y_training, y_inference, atol=1e-4)
    y_training.square().mean().backward()
    for g in (m.weight.grad, low.p_lo.grad, low.p_hi.grad, low.p_step.grad):
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    m.low = low
    packed = lb.pack_lowbit(holder, {"run": "r", "step": 0})
    assert packed["inputs"]["m"]["rotation"] == 0 and torch.equal(packed["weights"]["m"]["codes"], weights["codes"])


def test_rotation_lowers_4bit_error_with_large_channels():
    from segesr.quant_calib import plan
    torch.manual_seed(0)
    w, x = torch.randn(32, 256), torch.randn(500, 256)
    x[:, :3] *= 50
    plain = plan(w, x, 8, 4, None, (0.0,))[0]
    rotated = plan(w, x, 8, 4, lb.rotation(256, 0), (0.0,))[0]
    assert rotated < 0.3 * plain


def test_entries_without_rotation_are_unchanged():
    m, x = nn.Linear(16, 4), torch.randn(3, 16)
    entry = lb.pack_input(torch.tensor(-2.0), torch.tensor(2.0), 4)
    assert "rotation" not in entry and lb.rotation_of(entry, 16) is None
    s = lb.input_scale(entry, m)
    assert torch.equal(lb.quant_input(x, s, None, entry["lo"], entry["hi"], 4),
                       lb.QuantInput.apply(x, s, entry["lo"], entry["hi"], 4))


@pytest.mark.parametrize("conv", [True, False])
def test_rotated_input_quantizer_matches_the_composite_and_keeps_only_x(conv):
    """RotQuantInput == rotate, QuantInput with s = 1, rotate back (the form it replaces), outputs and gradients; for the
    backward pass it keeps the input only, not float32 rotated copies."""
    torch.manual_seed(0)
    channels = 48
    x = (torch.randn(2, channels, 5, 5) if conv else torch.randn(3, 4, channels)).half().float()
    s = torch.rand(channels).add(0.5)
    s = s.reshape(1, -1, 1, 1) if conv else s
    R, dim = lb.rotation(channels, 3), 1 if conv else -1
    g = torch.randn_like(x)

    def composite(x, lo, hi):
        v = lb.rotate(x.float() / s, R, dim)
        v = lb.QuantInput.apply(v, torch.ones(()), lo, hi, 4)
        return (lb.rotate(v, R.T, dim) * s).to(x.dtype)

    outs = []
    for f in (composite, lambda x, lo, hi: lb.quant_input(x, s, R, lo, hi, 4)):
        xi = x.clone().requires_grad_(True)
        lo, hi = torch.tensor(-1.5, requires_grad=True), torch.tensor(1.2, requires_grad=True)
        y = f(xi, lo, hi)
        (y * g).sum().backward()
        outs.append((y.detach(), xi.grad, lo.grad, hi.grad))
    for a, b in zip(*outs):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        lb.quant_input(x.clone().requires_grad_(True), s, R, torch.tensor(-1.5), torch.tensor(1.2), 4)
    big = [t for t in saved if t.numel() == x.numel()]
    assert len(big) == 1 and big[0].dtype == x.dtype


@pytest.mark.parametrize("conv", [True, False])
def test_rotated_weight_quantizer_matches_the_composite_and_keeps_only_w(conv):
    """RotQuantWeight == rotate, QuantWeight with s = 1, rotate back (the form it replaces), outputs and gradients; for
    the backward pass it keeps only the parameter, not float32 rotated copies of it."""
    torch.manual_seed(0)
    w0 = torch.randn(16, 48, 3, 3) if conv else torch.randn(16, 48)
    s = lb.along_inputs(torch.rand(48).add(0.5), w0)
    R = lb.rotation(48, 5)
    step0 = lb.weight_step(lb.rotate(w0 * s, R, 1), 4)
    g = torch.randn_like(w0)

    def composite(w, step):
        q = lb.QuantWeight.apply(lb.rotate(w * s, R, 1), torch.ones(()), step, 4)
        return lb.rotate(q, R.T, 1) / s

    outs = []
    for f in (composite, lambda w, step: lb.RotQuantWeight.apply(w, s, R, step, 4)):
        w = w0.clone().requires_grad_(True)
        p = torch.zeros_like(step0, requires_grad=True)
        y = f(w, step0 * p.exp())
        (y * g).sum().backward()
        outs.append((y.detach(), w.grad, p.grad))
    for a, b in zip(*outs):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)

    w = w0.clone().requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        lb.RotQuantWeight.apply(w, s, R, step0, 4)
    big = [t for t in saved if t.numel() == w.numel()]
    assert len(big) == 1 and big[0].data_ptr() == w.data_ptr()
