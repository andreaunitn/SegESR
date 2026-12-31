"""
8- and 4-bit weights and low-bit inputs for the UNet of FreqOrtho-SR, on top of the 1-bit weights of segesr/binary.py
(roadmap: binary).

Inputs of a layer: x / s rounded to a uniform grid of 2^bits values with zero point between lo and hi, one range per
layer. s is one factor per input channel (as in SmoothQuant), folded into the weights: only the layers with 8- or 4-bit
weights have it, for those with 1-bit weights (+-1) s = 1. Weights of 4 or 8 bits: W s rounded to 2^bits - 1 symmetric
values, one step per output channel. LoRAs (they read the original input), biases, conv_in, conv_out, the time embedding
and the products between activations in the attention are not quantized. The quantization is simulated in floating point.

Rotation (optional, layers with 8- or 4-bit weights; roadmap: binary-rot-a4): the input channels are also turned by an
orthogonal matrix R after the scaling, x W^T = ((x / s) R) (W s R)^T, so that a few channels with large values are
spread over all of them; (x / s) R is quantized and W s R gets the weight steps. R is not stored: rotation() makes it
from the channel count and a seed.

A low-bit checkpoint (binary/make_lowbit.py makes the first one, train.py --lowbit trains it) is a binary checkpoint
(segesr/binary.py) with two more entries:
  inputs   layer -> bits, lo, hi and, with 8- or 4-bit weights, scale (s) and optionally rotation (its seed)
  weights  layer -> shape, bits, codes (packed integers) and step
and source, the run and step whose 1-bit weights it holds. Optionally vae: inputs and weights of the VAE layers in the
same format (fixed, not trained), applied by load_lowbit(model.vae, checkpoint["vae"]).

In training (attach) s is fixed, while lo, hi and the steps are learned (LSQ) as a factor exp(p) of their initial value,
so that the learning rate is a relative change; weights and inputs get the straight-through gradient, zero where they
are clipped. The two autograd functions keep only their arguments for the backward pass, to save memory.
"""

import math

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- rotation

def hadamard(n):
    h = torch.ones(1, 1)
    while len(h) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return h / math.sqrt(n)

def rotation(channels, seed=0):
    """Orthogonal channels x channels matrix: random signs x (random orthogonal of the odd part kron Hadamard), e.g.
    320 = 5 x 64. The same for the same channels and seed."""

    two = channels & -channels
    g = torch.Generator().manual_seed(seed * 100003 + channels)
    q, r = torch.linalg.qr(torch.randn(channels // two, channels // two, generator=g, dtype=torch.float64))
    q = (q * torch.sign(torch.diagonal(r))).contiguous()
    flips = torch.where(torch.rand(channels, generator=g) < 0.5, -1.0, 1.0).double()
    return (flips[:, None] * torch.kron(q, hadamard(two).double())).float()

def rotate(t, R, dim):
    """t times R along dimension dim (the input channels)."""
    return (t.movedim(dim, -1) @ R.to(t.device, t.dtype)).movedim(-1, dim)

def rotation_of(entry, channels, device="cpu"):
    """R of an `inputs` entry, or None."""
    seed = entry.get("rotation")
    return None if seed is None else rotation(channels, int(seed)).to(device)

# ---------------------------------------------------------------- quantizers

def fake_quant(x, lo, hi, bits):
    """x on the uniform grid of 2^bits values between lo <= 0 and hi >= 0 (zero is on the grid), clipped to it."""

    n = 2 ** bits - 1
    scale = ((hi - lo) / n).clamp_min(1e-8)
    zero = torch.round(-lo / scale)
    return ((torch.round(x / scale) + zero).clamp(0, n) - zero) * scale

def weight_step(w, bits, steps=24):
    """The step of smallest squared error on a symmetric grid of 2^bits - 1 values, one per output channel."""

    flat = w.flatten(1)
    top, n = flat.abs().amax(1, keepdim=True).clamp_min(1e-12), 2 ** (bits - 1) - 1
    best, out = torch.full_like(top, float("inf")), top / n
    for f in torch.linspace(1, 0.2, steps, device=w.device):
        step = top * f / n
        err = (torch.round(flat / step).clamp(-n, n) * step - flat).square().mean(1, keepdim=True)
        out, best = torch.where(err < best, step, out), torch.minimum(err, best)
    return out.reshape(-1, *[1] * (w.dim() - 1))

def weight_codes(w, step, bits):
    n = 2 ** (bits - 1) - 1
    return torch.round(w / step).clamp(-n, n)

def quant_weight(w, bits):
    step = weight_step(w, bits)
    return weight_codes(w, step, bits) * step

def along_inputs(v, w):
    return v.reshape(1, -1, *[1] * (w.dim() - 2))

class QuantInput(torch.autograd.Function):
    """s * fake_quant(x / s), in the precision of x."""

    @staticmethod
    def forward(ctx, x, s, lo, hi, bits):
        ctx.save_for_backward(x, s, lo, hi)
        ctx.bits = bits
        return (fake_quant(x.float() / s, lo, hi, bits) * s).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, s, lo, hi = ctx.saved_tensors
        n = 2 ** ctx.bits - 1
        step = ((hi - lo) / n).clamp_min(1e-8)
        v = x.float() / s / step
        code = torch.round(v) + torch.round(-lo / step)
        below, above = code < 0, code > n
        inside = ~(below | above)
        g_lo = g_hi = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            gs = g.float() * s
            rounding = (gs * inside * (torch.round(v) - v)).sum() / n
            g_lo = ((gs * below).sum() - rounding).reshape(lo.shape)
            g_hi = ((gs * above).sum() + rounding).reshape(hi.shape)
        return g * inside, None, g_lo, g_hi, None

class QuantWeight(torch.autograd.Function):
    """step * codes(w s) / s."""

    @staticmethod
    def forward(ctx, w, s, step, bits):
        ctx.save_for_backward(w, s, step)
        ctx.bits = bits
        return weight_codes(w * s, step, bits) * step / s

    @staticmethod
    def backward(ctx, g):
        w, s, step = ctx.saved_tensors
        n = 2 ** (ctx.bits - 1) - 1
        v = w * s / step
        inside = torch.round(v).abs() <= n
        d_step = torch.where(inside, torch.round(v) - v, v.sign() * n)
        g_step = (g / s * d_step).sum(tuple(range(1, w.dim())), keepdim=True)
        return g * inside, None, g_step, None

class RotQuantWeight(torch.autograd.Function):
    """codes((w s) R) step R^T / s, with the gradients of QuantWeight in the rotated basis. Keeps only w (the parameter
    itself) for the backward pass, not a float32 rotated copy of every weight."""

    @staticmethod
    def forward(ctx, w, s, R, step, bits):
        ctx.save_for_backward(w, s, R, step)
        ctx.bits = bits
        return rotate(weight_codes(rotate(w * s, R, 1), step, bits) * step, R.T, 1) / s

    @staticmethod
    def backward(ctx, g):
        w, s, R, step = ctx.saved_tensors
        n = 2 ** (ctx.bits - 1) - 1
        v = rotate(w * s, R, 1) / step
        gq = rotate(g / s, R, 1)   # gradient of the quantized rotated weight
        inside = torch.round(v).abs() <= n
        g_step = None
        if ctx.needs_input_grad[3]:
            d_step = torch.where(inside, torch.round(v) - v, v.sign() * n)
            g_step = (gq * d_step).sum(tuple(range(1, w.dim())), keepdim=True)
        gw = rotate(gq * inside, R.T, 1) * s if ctx.needs_input_grad[0] else None
        return gw, None, None, g_step, None

# ---------------------------------------------------------------- checkpoint

def pack_codes(codes, bits):
    codes = codes.detach().cpu().to(torch.int8).numpy().reshape(-1)
    if bits == 8:
        return torch.from_numpy(codes.copy())
    codes = (codes + 8).astype(np.uint8)
    codes = np.append(codes, np.uint8(0)) if len(codes) % 2 else codes
    return torch.from_numpy(codes[::2] << 4 | codes[1::2])

def unpack_codes(entry):
    codes = entry["codes"].numpy()
    if entry["bits"] == 4:
        codes = np.stack([codes >> 4, codes & 15], 1).reshape(-1).astype(np.int16) - 8
    return torch.from_numpy(codes[:int(np.prod(entry["shape"]))].astype(np.float32)).reshape(entry["shape"])

def pack_weight(w, s, step, bits, R=None):
    """Entry of `weights`: w is the full-precision weight, s one factor per input channel (any shape), R the rotation
    or None; step is that of W s R."""

    if bits not in (4, 8):
        raise ValueError(f"weights of {bits} bits")
    w = w.detach().float()
    ws = w * along_inputs(s.to(w.device), w)
    ws = ws if R is None else rotate(ws, R, 1)
    return {"shape": list(w.shape), "bits": bits, "step": step.detach().float().flatten().cpu(),
            "codes": pack_codes(weight_codes(ws, step.to(w.device), bits), bits)}

def pack_input(lo, hi, bits, s=None, rotation_seed=None):
    out = {"bits": bits, "lo": lo.detach().float().cpu().reshape(()), "hi": hi.detach().float().cpu().reshape(())}
    if s is not None:
        out["scale"] = s.detach().float().flatten().cpu()
    if rotation_seed is not None:
        out["rotation"] = int(rotation_seed)
    return out

def unpack_weight(entry, scale, R=None):
    """The weight the layer computes with in floating point: step * codes, turned back by R^T, divided by s."""
    w = unpack_codes(entry) * entry["step"].reshape(-1, *[1] * (len(entry["shape"]) - 1))
    w = w if R is None else rotate(w, R.T.cpu(), 1)
    return w / along_inputs(scale, w)

class RotQuantInput(torch.autograd.Function):
    """s * fake_quant((x / s) R) R^T in the precision of x, with the gradients of QuantInput in the rotated basis. Keeps
    only x for the backward pass and computes the rotation again there: the float32 rotated copies of the inputs of
    every layer do not fit the 24 GB of training."""

    @staticmethod
    def forward(ctx, x, s, R, lo, hi, bits, dim):
        ctx.save_for_backward(x, s, R, lo, hi)
        ctx.bits, ctx.dim = bits, dim
        v = rotate(x.float() / s, R, dim)
        return (rotate(fake_quant(v, lo, hi, bits), R.T, dim) * s).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, s, R, lo, hi = ctx.saved_tensors
        n, dim = 2 ** ctx.bits - 1, ctx.dim
        step = ((hi - lo) / n).clamp_min(1e-8)
        v = rotate(x.float() / s, R, dim) / step
        code = torch.round(v) + torch.round(-lo / step)
        below, above = code < 0, code > n
        inside = ~(below | above)
        gv = rotate(g.float() * s, R, dim)   # gradient of the quantized rotated input
        g_lo = g_hi = None
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
            rounding = (gv * inside * (torch.round(v) - v)).sum() / n
            g_lo = ((gv * below).sum() - rounding).reshape(lo.shape)
            g_hi = ((gv * above).sum() + rounding).reshape(hi.shape)
        gx = (rotate(gv * inside, R.T, dim) / s).to(x.dtype) if ctx.needs_input_grad[0] else None
        return gx, None, None, g_lo, g_hi, None, None

def quant_input(x, s, R, lo, hi, bits):
    """s * fake_quant((x / s) R) R^T in the precision of x, with the straight-through gradient; R None: QuantInput."""
    if R is None:
        return QuantInput.apply(x, s, lo, hi, bits)
    return RotQuantInput.apply(x, s, R, lo, hi, bits, 1 if s.dim() == 4 else -1)

def input_scale(entry, module):
    """s in the shape that multiplies the input of the layer."""

    s = entry.get("scale", torch.ones(1))
    return s.reshape((1, -1, 1, 1) if isinstance(module, nn.Conv2d) else (-1,)).to(module.weight.device)

def load_lowbit(unet, checkpoint):
    """Inference form: the 4- and 8-bit weights replace the originals, a forward pre-hook quantizes the inputs. Returns
    the hooks. A checkpoint with 1-bit weights only (no inputs, no weights) changes nothing."""

    modules, handles = dict(unet.named_modules()), []
    with torch.no_grad():
        for name, entry in checkpoint.get("weights", {}).items():
            w, inputs = modules[name].weight, checkpoint["inputs"][name]
            w.copy_(unpack_weight(entry, inputs["scale"], rotation_of(inputs, w.shape[1])).to(w.device, w.dtype))
            modules[name].cost_weight_bits = entry["bits"]   # storage, read by the cost probe (data_tools/cost_hook)
    for name, entry in checkpoint.get("inputs", {}).items():
        m = modules[name]
        device = m.weight.device
        args = (input_scale(entry, m), rotation_of(entry, m.weight.shape[1], device), entry["lo"].to(device),
                entry["hi"].to(device), entry["bits"])
        handles.append(m.register_forward_pre_hook(
            lambda module, inputs, args=args: (quant_input(inputs[0], *args), *inputs[1:])))
    return handles

# ---------------------------------------------------------------- training

class LowBit(nn.Module):
    """Quantizers of one layer in training: fixed s, learned factors of lo, hi and (4 and 8 bits) the weight steps."""

    def __init__(self, module, inputs, weights=None):
        super().__init__()
        device = module.weight.device
        self.a_bits, self.w_bits = inputs["bits"], weights["bits"] if weights else 1
        self.register_buffer("s", input_scale(inputs, module))
        self.register_buffer("lo0", inputs["lo"].to(device))
        self.register_buffer("hi0", inputs["hi"].to(device))
        self.p_lo, self.p_hi = (nn.Parameter(torch.zeros((), device=device)) for _ in range(2))
        self.rotation_seed = inputs.get("rotation")
        self.register_buffer("R", rotation_of(inputs, module.weight.shape[1], device))
        if weights:
            self.register_buffer("s_w", along_inputs(inputs["scale"], module.weight).to(device))
            self.register_buffer("step0", weights["step"].reshape(-1, *[1] * (module.weight.dim() - 1)).to(device))
            self.p_step = nn.Parameter(torch.zeros_like(self.step0))

    def range(self):
        return self.lo0 * self.p_lo.exp(), self.hi0 * self.p_hi.exp()

    def step(self):
        return self.step0 * self.p_step.exp()

    def input(self, x):
        return quant_input(x, self.s, self.R, *self.range(), self.a_bits)

    def weight(self, w):
        if self.R is None:
            return QuantWeight.apply(w, self.s_w, self.step(), self.w_bits)
        return RotQuantWeight.apply(w, self.s_w, self.R, self.step(), self.w_bits)

def attach(unet, checkpoint):
    """Training form, after binarize_layers() on every layer of the checkpoint. Returns the learned factors."""

    modules, params = dict(unet.named_modules()), []
    for name, inputs in checkpoint["inputs"].items():
        modules[name].low = LowBit(modules[name], inputs, checkpoint["weights"].get(name))
        params += list(modules[name].low.parameters())
    return params

def pack_lowbit(unet, source):
    """`inputs`, `weights` and `source` of the checkpoint, from the training form."""

    out = {"format": "lowbit-v1", "inputs": {}, "weights": {}, "source": source}
    with torch.no_grad():
        for name, m in unet.named_modules():
            low = getattr(m, "low", None)
            if low is None:
                continue
            out["inputs"][name] = pack_input(*low.range(), low.a_bits, low.s if low.w_bits > 1 else None,
                                             low.rotation_seed)
            if low.w_bits > 1:
                out["weights"][name] = pack_weight(m.weight, low.s, low.step(), low.w_bits, low.R)
    return out

def load_shadows(unet, checkpoint, state_path):
    """The full-precision shadow weights behind the 1-bit weights of the checkpoint, from the state of the run that
    trained them; refuses a state with other signs."""

    state = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)   # our own file
    modules, layers = dict(unet.named_modules()), checkpoint["layers"]
    names = [n for n in modules if n in layers]   # the order of binarize_layers()
    if state["step"] != checkpoint["source"]["step"] or len(state["shadow"]) != len(names):
        raise SystemExit(f"{state_path}: step {state['step']}, {len(state['shadow'])} tensors; the checkpoint has "
                         f"{len(names)} layers of step {checkpoint['source']['step']}")
    with torch.no_grad():
        for name, value in zip(names, state["shadow"]):
            bits = np.packbits((value.float() >= 0).numpy().reshape(-1))
            if list(value.shape) != layers[name]["shape"] or not np.array_equal(bits, layers[name]["bits"].numpy()):
                raise SystemExit(f"{state_path}: the signs of {name} are not those of the checkpoint")
            modules[name].weight.copy_(value)
    return len(names)
