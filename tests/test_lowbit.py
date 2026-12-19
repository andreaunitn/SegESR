import copy

import pytest
import torch
import torch.nn as nn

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
