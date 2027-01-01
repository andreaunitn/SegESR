"""
Real speed on CPU of the compressed model (roadmap: binary-speed), cheap test before any full kernel.

The quantization of the training is simulated (fp16 products), so the measured time is that of FreqOrtho-SR. This
script measures what a real CPU implementation would give, without training (the weights do not change the time):

pipeline  (a) fp32 times of the whole FreqOrtho-SR on CPU for one 512 x 512 image: frequency features, VAE encoder,
          UNet, VAE decoder (PyTorch, the threads of --threads); then one pass with hooks that records every Conv2d and
          Linear of the UNet and the VAE: shape, input size, time in context and role (binary: 1-bit layer of mix_hr;
          kept: binarizable layer of the groups mix_hr keeps, 8 bits in W8A8; other: conv_in, conv_out, time
          embedding, LoRAs, kept in full precision; vae).
layers    (b) each distinct layer alone: fp32 (PyTorch), INT8 of PyTorch (fbgemm / x86 quantized engine, the optimized
          reference); for the 1-bit layers also the kernels of binary/cpu_kernels.cpp: our INT8 with the same tiling,
          W1A8 with unpacked signs (w1u) and W1A8 with lookup tables (w1lut). The three kernels must give the same
          integers on the same signs (checked on every layer). Convolutions: im2col + product, im2col included.
e2e       (c) the whole model timed with the layers really replaced (no projection): fp32; INT8 everywhere
          (binarizable layers in PyTorch INT8); ours (1-bit layers with the W1A8 lookup-table kernel, kept layers in
          PyTorch INT8), VAE in fp32 as in the W8A8 model. Inputs quantized per tensor at each layer (dynamic, timed).
          Check: W1A8 against the same layer in fp32 on the dequantized input (relative error, must stay below 1e-4:
          the integer product is exact, the fp32 reference rounds).
report    times per stage and per role, UNet and pipeline projected for INT8 everywhere and for our W8A8 model (kept
          layers INT8, 1-bit layers with the faster W1A8 kernel), and the rule.
          Projection: the measured fp32 time minus the in-context fp32 time of the replaced layers plus their time
          alone in the quantized form. The quantization of the activations between layers is not counted (the same
          for INT8 and W1A8).

Rule, fixed before the results: on the 1-bit layers, at the largest thread count (deployment), sum of the INT8 times
of PyTorch / sum of the W1A8 times (faster kernel per layer) >= 1.5: PASSED, a full kernel is worth writing (the VAE
stays the main cost, see the report); otherwise FAILED: on this CPU the 1-bit weights save memory, not time.
Also printed: the same ratio at 1 thread and against our INT8 kernel (same engineering effort).
Result (26 Dec, job 1077447, AMD EPYC 7301, AVX2 without VNNI): PASSED. On the 1-bit layers W1A8 with lookup tables
is 2.38x faster than PyTorch INT8 at 16 threads (0.197 against 0.468 s) and 2.89x at 1 thread; the unpacked W1A8 is as
fast as INT8. Whole pipeline only 1.02-1.03x against INT8 everywhere: the VAE is 75% of the time at 1 thread, and on
this CPU PyTorch INT8 is hardly faster than fp32 (the kept high-resolution layers: 10.4 against 10.6 s at 1 thread).
Measured end to end (job 1077509, same CPU): UNet ours 4.34 s against INT8 everywhere 4.67 and fp32 5.18 at 16
threads (1.08x INT8, 1.19x fp32), 26.2 against 32.8 and 30.6 s at 1 thread (1.25x INT8, 1.17x fp32); pipeline
1.01x INT8 at 16 threads, 1.05x at 1 thread (VAE fp32 ~70% of the time). W1A8 check: max relative error 4.7e-5.

AdcSR (--base adcsr, roadmap: binary-adcsr-speed; AdcSR environment, its code needs a recent diffusers): the same
three measures on the AdcSR variant (LR 128 x 128 -> SR 512 x 512): the stage "features" is the pixel unshuffle of
the input, "vae_enc" is empty (AdcSR has no encoder), "vae" is its halved decoder (kept in fp32, as in the W8A8 model).
With no VAE encoder and a small decoder, the UNet is a larger share of the time than in FreqOrtho-SR.
Rule for AdcSR, fixed before the results: measured end to end (e2e) at 1 thread, the pipeline with our kernel (1-bit
layers W1A8, kept layers INT8) >= 1.3x faster than INT8 everywhere: PASSED; otherwise FAILED. Also printed at 16
threads and against fp32.

Usage (from the repository root, one-step environment; on the cluster: cluster/binary/cpu_speed.sh):
  python binary/cpu_speed.py pipeline --threads 16 --out preset/train_output/binary_speed
  python binary/cpu_speed.py layers --threads 16 --out preset/train_output/binary_speed
  python binary/cpu_speed.py e2e --threads 16 --out preset/train_output/binary_speed
  python binary/cpu_speed.py report --out preset/train_output/binary_speed
Outputs in <out>/: pipeline_<threads>.json, layers_<threads>.json, e2e_<threads>.json.
"""

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # the repository root, for segesr and train
from segesr.binary import DEFAULT_WEIGHTS, binarizable, build_model, clear_gate_records, denoised, position_group

MIX_HR_KEEP = ["down0", "down1", "up2", "up3"]
SIZE = 512
PAD32 = 32

# ---------------------------------------------------------------- kernels

_kernels = None

def kernels():
    global _kernels
    if _kernels is None:
        from torch.utils.cpp_extension import load
        _kernels = load(name="segesr_cpu_kernels", sources=[str(ROOT / "binary" / "cpu_kernels.cpp")],
                        extra_cflags=["-O3", "-mavx2", "-mfma", "-fopenmp"], extra_ldflags=["-fopenmp"],
                        verbose=False)
    return _kernels

def roundup(x, m):
    return (x + m - 1) // m * m

def pack_bits(s):
    """+1 / -1 int8 [N][K] -> bits uint8 [N][K/8] (bit set: -1; bit i of byte b: k = 8b + i)."""

    n, k = s.shape
    b = (s < 0).to(torch.int32).view(n, k // 8, 8) << torch.arange(8, dtype=torch.int32)
    return b.sum(-1).to(torch.uint8).contiguous()

def pack_idx(s):
    """+1 / -1 int8 [N][K] -> 4-bit indices uint8 [N/32][K/4][16] (byte t: channel 32b + t low, 32b + 16 + t high)."""

    n, k = s.shape
    nib = ((s < 0).to(torch.int32).view(n, k // 4, 4) << torch.arange(4, dtype=torch.int32)).sum(-1)   # [N][G]
    nib = nib.view(n // 32, 2, 16, k // 4)                       # [NB][half][t][G]
    out = nib[:, 0] | (nib[:, 1] << 4)                            # [NB][t][G]
    return out.permute(0, 2, 1).to(torch.uint8).contiguous()     # [NB][G][t]

def random_signs(n, k, gen):
    return (torch.randint(0, 2, (n, k), generator=gen, dtype=torch.int8) * 2 - 1).contiguous()

# ---------------------------------------------------------------- model on CPU

def _cpu(d):
    if isinstance(d, str) and d.startswith("cuda"):
        return "cpu"
    if isinstance(d, torch.device) and d.type == "cuda":
        return torch.device("cpu")
    return d

@contextlib.contextmanager
def cpu_only():
    """The FreqOrtho-SR code puts its modules on "cuda" explicitly: map every such device to the CPU while building."""

    saved = (nn.Module.to, nn.Module.cuda, torch.Tensor.to, torch.Tensor.cuda, torch.tensor, torch.load)
    module_to, tensor_to, tensor, load = saved[0], saved[2], saved[4], saved[5]
    def fix(a, k):
        return tuple(_cpu(x) for x in a), {key: _cpu(v) if key == "device" else v for key, v in k.items()}
    def m_to(self, *a, **k):
        a, k = fix(a, k)
        return module_to(self, *a, **k)
    def t_to(self, *a, **k):
        a, k = fix(a, k)
        return tensor_to(self, *a, **k)
    def t_new(*a, **k):
        a, k = fix(a, k)
        return tensor(*a, **k)
    def t_load(*a, **k):
        k.setdefault("map_location", "cpu")
        return load(*a, **k)
    nn.Module.to, nn.Module.cuda = m_to, lambda self, *a, **k: self
    torch.Tensor.to, torch.Tensor.cuda = t_to, lambda self, *a, **k: self
    torch.tensor, torch.load = t_new, t_load
    try:
        yield
    finally:
        nn.Module.to, nn.Module.cuda, torch.Tensor.to, torch.Tensor.cuda, torch.tensor, torch.load = saved

def vae_of(model):
    """The VAE of FreqOrtho-SR, or the halved decoder of AdcSR (named vae.<...> in the results, stage vae_dec)."""

    return model.vae if model.vae is not None else model.decoder

def roles(model):
    """Role of every Conv2d / Linear of the UNet and the VAE (AdcSR: its decoder), by module name."""

    out = {}
    binary_names = {n for n, _ in binarizable(model.unet)}
    for name, m in model.unet.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if name not in binary_names:
                out["unet." + name] = "other"
            else:
                out["unet." + name] = "kept" if position_group(name) in MIX_HR_KEEP else "binary"
    for name, m in vae_of(model).named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            out["vae." + name] = "vae"
    return out

def stage_of(name):
    if name.startswith("unet."):
        return "unet"
    return "vae_enc" if name.startswith(("vae.encoder", "vae.quant_conv")) else "vae_dec"

def spec_of(m, x):
    if isinstance(m, nn.Conv2d):
        assert m.groups == 1 and m.dilation == (1, 1) and m.kernel_size[0] == m.kernel_size[1]
        return {"kind": "conv", "cin": m.in_channels, "cout": m.out_channels, "k": m.kernel_size[0],
                "stride": m.stride[0], "pad": m.padding[0], "h": x.shape[-2], "w": x.shape[-1], "bias": m.bias is not None}
    return {"kind": "linear", "cin": m.in_features, "cout": m.out_features, "m": x.numel() // x.shape[-1],
            "bias": m.bias is not None}

def input_size(base):
    """Side of the model input for a 512 x 512 output: the bicubic 512 (FreqOrtho-SR) or the LR 128 (AdcSR)."""

    return SIZE // 4 if base == "adcsr" else SIZE

def load_model(sd_path, base="freqortho"):
    """The base model on the CPU in fp32, with the empty prompt encoded (AdcSR: no prompt, a dummy tensor)."""

    torch.manual_seed(0)
    with cpu_only():
        model = build_model(base, DEFAULT_WEIGHTS[base], sd_path, **({"device": "cpu"} if base == "adcsr" else {}))
    with torch.no_grad():
        prompt = model.encode_prompt([""]).float()
    model.text_encoder = None
    model.unet.eval()
    return model, prompt

def runner(model, prompt, lq):
    """One timed pass of the whole model: frequency features, VAE encoder, UNet, VAE decoder (seconds per stage).
    AdcSR: pixel unshuffle (as features), no encoder (0), UNet, halved decoder."""

    if model.vae is None:
        @torch.no_grad()
        def run_adcsr():
            t = {}
            s = time.perf_counter()
            x = model.encode_input(lq)
            t["features"] = time.perf_counter() - s
            t["vae_enc"] = 0.0
            s = time.perf_counter()
            pred = model.run_unet(x)
            t["unet"] = time.perf_counter() - s
            s = time.perf_counter()
            run_adcsr.image = model.decode_output(pred)
            t["vae_dec"] = time.perf_counter() - s
            run_adcsr.pred = pred
            return t
        return run_adcsr
    import train   # not for AdcSR: its folder, first in sys.path once built, has a train.py of its own
    sf = model.vae.config.scaling_factor

    @torch.no_grad()
    def run():
        t = {}
        s = time.perf_counter()
        model.set_freq_features_for_lora(model.extract_freq_features(lq))
        t["features"] = time.perf_counter() - s
        s = time.perf_counter()
        z = train.vae_latents(model.vae, lq)
        t["vae_enc"] = time.perf_counter() - s
        s = time.perf_counter()
        pred = train.unet_pred(model, z, prompt)
        t["unet"] = time.perf_counter() - s
        s = time.perf_counter()
        run.image = model.vae.decode(denoised(model, z, pred) / sf).sample
        t["vae_dec"] = time.perf_counter() - s
        clear_gate_records(model.unet)
        run.pred = pred
        return t
    return run

def pipeline(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model, prompt = load_model(args.sd_path, args.base)
    side = input_size(args.base)
    lq = torch.rand(1, 3, side, side) * 2 - 1
    run = runner(model, prompt, lq)

    run()   # warm-up
    times = [run() for _ in range(args.reps)]
    stages = {k: statistics.median(t[k] for t in times) for k in times[0]}
    print(f"threads {args.threads}: " + ", ".join(f"{k} {v:.2f} s" for k, v in stages.items()), flush=True)

    role = roles(model)
    layers, handles, start = {}, [], {}
    for prefix, root in (("unet.", model.unet), ("vae.", vae_of(model))):
        for name, m in root.named_modules():
            full = prefix + name
            if full not in role:
                continue
            def pre(mod, inp, full=full):
                start[full] = time.perf_counter()
            def post(mod, inp, outp, full=full):
                dt = time.perf_counter() - start[full]
                if full not in layers:
                    layers[full] = {"role": role[full], "stage": stage_of(full), "spec": spec_of(mod, inp[0]), "ctx_s": 0.0}
                layers[full]["ctx_s"] += dt
            handles += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    run()
    for h in handles:
        h.remove()
    result = {"threads": args.threads, "base": args.base, "size": SIZE, "reps": args.reps, "stages_s": stages,
              "all_runs_s": times, "layers": layers}
    (out / f"pipeline_{args.threads}.json").write_text(json.dumps(result, indent=1) + "\n")
    for st in ("unet", "vae_enc", "vae_dec"):
        ctx = sum(l["ctx_s"] for l in layers.values() if l["stage"] == st)
        print(f"{st}: {sum(l['stage'] == st for l in layers.values())} layers, {ctx:.2f} s in Conv2d / Linear "
              f"of {stages[st]:.2f} s", flush=True)

# ---------------------------------------------------------------- layers

def bench(fn, min_time=0.3, min_reps=3, max_reps=30):
    fn()
    times = []
    total = 0.0
    while len(times) < min_reps or (total < min_time and len(times) < max_reps):
        s = time.perf_counter()
        fn()
        dt = time.perf_counter() - s
        times.append(dt)
        total += dt
    return statistics.median(times)

def key_of(spec, role):
    return json.dumps({"role": role, **spec}, sort_keys=True)

def fp32_and_int8(spec, gen):
    """Times of the layer in fp32 (PyTorch) and in INT8 (PyTorch quantized engine)."""

    import torch.ao.nn.quantized as nnq
    cin, cout = spec["cin"], spec["cout"]
    if spec["kind"] == "conv":
        k = spec["k"]
        layer = nn.Conv2d(cin, cout, k, spec["stride"], spec["pad"], bias=spec["bias"])
        x = torch.randn(1, cin, spec["h"], spec["w"], generator=gen)
        q = nnq.Conv2d(cin, cout, k, spec["stride"], spec["pad"], bias=spec["bias"])
        qx = torch.quantize_per_tensor(x, 0.05, 128, torch.quint8).contiguous(memory_format=torch.channels_last)
    else:
        layer = nn.Linear(cin, cout, bias=spec["bias"])
        x = torch.randn(spec["m"], cin, generator=gen)
        q = nnq.Linear(cin, cout, bias_=spec["bias"])
        qx = torch.quantize_per_tensor(x, 0.05, 128, torch.quint8)
    w = layer.weight.detach()
    qw = torch.quantize_per_channel(w, w.abs().amax(dim=tuple(range(1, w.dim()))) / 127 + 1e-8,
                                    torch.zeros(cout, dtype=torch.long), 0, torch.qint8)
    q.set_weight_bias(qw, layer.bias.detach() if spec["bias"] else None)
    q.scale, q.zero_point = 0.05, 128
    with torch.no_grad():
        return {"fp32": bench(lambda: layer(x)), "int8": bench(lambda: q(qx))}

def ours(spec, gen):
    """Times of our kernels on the layer (im2col included for convolutions) and the agreement check."""

    K = kernels()
    cin, cout = spec["cin"], spec["cout"]
    n = roundup(cout, PAD32)
    if spec["kind"] == "conv":
        k = spec["k"]
        x = torch.randint(0, 256, (spec["h"], spec["w"], cin), generator=gen, dtype=torch.uint8)
        im2col = lambda: K.im2col_u8(x, k, spec["stride"], spec["pad"], 128)
        A = im2col()
        t_im2col = bench(im2col)
    else:
        A = torch.zeros(spec["m"], roundup(cin, PAD32), dtype=torch.uint8)
        A[:, :cin] = torch.randint(0, 256, (spec["m"], cin), generator=gen, dtype=torch.uint8)
        t_im2col = 0.0
    s = random_signs(n, A.shape[1], gen)
    bits, idx = pack_bits(s), pack_idx(s)
    c = [K.gemm_i8(A, s), K.gemm_w1u(A, bits), K.gemm_w1lut(A, idx, n)]
    agree = all(torch.equal(c[0], x) for x in c[1:])
    r = {"im2col": t_im2col, "i8": t_im2col + bench(lambda: K.gemm_i8(A, s)),
         "w1u": t_im2col + bench(lambda: K.gemm_w1u(A, bits)),
         "w1lut": t_im2col + bench(lambda: K.gemm_w1lut(A, idx, n)), "agree": agree}
    r["w1"] = min(r["w1u"], r["w1lut"])
    return r

def layers(args):
    out = Path(args.out)
    torch.set_num_threads(args.threads)
    torch.backends.quantized.engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    spec_file = Path(args.specs) if args.specs else max(out.glob("pipeline_*.json"), key=lambda p: p.stat().st_mtime)
    recorded = json.loads(spec_file.read_text())["layers"]
    unique = {}
    for name, l in recorded.items():
        u = unique.setdefault(key_of(l["spec"], l["role"]), {"spec": l["spec"], "role": l["role"], "names": []})
        u["names"].append(name)
    print(f"{len(unique)} distinct layers of {len(recorded)}, threads {args.threads}, "
          f"engine {torch.backends.quantized.engine}", flush=True)
    gen = torch.Generator().manual_seed(0)
    start = time.time()
    results = []
    for i, u in enumerate(unique.values()):
        r = {**u, **fp32_and_int8(u["spec"], gen)}
        if u["role"] == "binary":
            r.update(ours(u["spec"], gen))
            if not r["agree"]:
                raise SystemExit(f"kernels disagree on {u['spec']}")
        results.append(r)
        print(f"{i + 1}/{len(unique)} {u['role']:6s} {json.dumps(u['spec'])} x{len(u['names'])}: "
              + " ".join(f"{k} {r[k] * 1e3:.2f}" for k in ("fp32", "int8", "i8", "w1u", "w1lut") if k in r)
              + f" ms ({time.time() - start:.0f} s)", flush=True)
    (out / f"layers_{args.threads}.json").write_text(json.dumps({"threads": args.threads, "spec_file": spec_file.name,
                                                                "engine": torch.backends.quantized.engine,
                                                                "layers": results}, indent=1) + "\n")

# ---------------------------------------------------------------- end to end

def act_quant(x, qmax=255):
    """Scale and zero point of an 8-bit per-tensor quantization of x from its min and max (0 always representable)."""

    lo, hi = torch.aminmax(x)
    lo, hi = min(lo.item(), 0.0), max(hi.item(), 0.0)
    scale = max((hi - lo) / qmax, 1e-8)
    return scale, int(min(max(round(-lo / scale), 0), qmax))

class W1A8(nn.Module):
    """A 1-bit layer computed with the lookup-table kernel: weights alpha * sign(w) per output channel, inputs
    quantized to 8 bits per tensor from their min and max (dynamic, measured in the time); output in fp32.
    check: a list that receives the relative error against the same computation in fp32 (dequantized input)."""

    def __init__(self, m):
        super().__init__()
        w = m.weight.detach().float()
        self.conv = isinstance(m, nn.Conv2d)
        if self.conv:
            assert m.groups == 1 and m.dilation == (1, 1) and m.kernel_size[0] == m.kernel_size[1]
            self.k, self.stride, self.pad = m.kernel_size[0], m.stride[0], m.padding[0]
            wm = w.permute(0, 2, 3, 1).reshape(w.shape[0], -1)   # the column order of im2col: (ky, kx, c)
        else:
            wm = w
        self.n, self.kdim = wm.shape
        self.np_, self.kp = roundup(self.n, PAD32), roundup(self.kdim, PAD32)
        s = torch.ones(self.np_, self.kp, dtype=torch.int8)   # padding: +1 against zero inputs
        s[:self.n, :self.kdim] = torch.where(wm >= 0, 1, -1).to(torch.int8)
        self.idx = pack_idx(s)
        self.rowsum = s[:self.n, :self.kdim].sum(1).float()
        self.alpha = wm.abs().mean(1)
        self.bias = None if m.bias is None else m.bias.detach().float()
        self.weight_ref = (self.alpha[:, None] * torch.where(w.reshape(self.n, -1) >= 0, 1.0, -1.0)).view_as(w)
        self.check = None

    def forward(self, x):
        K = kernels()
        scale, zp = act_quant(x)
        if self.conv:
            assert x.shape[0] == 1
            h, w = x.shape[-2:]
            q = torch.quantize_per_tensor(x[0].permute(1, 2, 0).contiguous(), scale, zp, torch.quint8).int_repr()
            if self.k == 1 and self.stride == 1 and self.kdim == self.kp:
                A, ho, wo = q.view(h * w, -1), h, w
            else:
                A = K.im2col_u8(q, self.k, self.stride, self.pad, zp)
                ho, wo = (h + 2 * self.pad - self.k) // self.stride + 1, (w + 2 * self.pad - self.k) // self.stride + 1
        else:
            shape = x.shape
            A = torch.quantize_per_tensor(x.reshape(-1, shape[-1]).contiguous(), scale, zp, torch.quint8).int_repr()
            if self.kdim != self.kp:
                A = torch.nn.functional.pad(A, (0, self.kp - self.kdim))
        c = K.gemm_w1lut(A, self.idx, self.np_)[:, :self.n]
        y = (c.float() - zp * self.rowsum) * (scale * self.alpha)
        if self.bias is not None:
            y += self.bias
        y = y.view(1, ho, wo, self.n).permute(0, 3, 1, 2).contiguous() if self.conv else y.view(*shape[:-1], self.n)
        if self.check is not None:
            xd = torch.quantize_per_tensor(x, scale, zp, torch.quint8).dequantize()
            ref = (torch.nn.functional.conv2d(xd, self.weight_ref, self.bias, self.stride, self.pad) if self.conv
                   else torch.nn.functional.linear(xd, self.weight_ref, self.bias))
            self.check.append(((y - ref).norm() / ref.norm().clamp_min(1e-12)).item())
        return y

class Int8(nn.Module):
    """A layer in INT8 with the PyTorch quantized engine: per-channel weights, inputs quantized per tensor from their
    min and max on 7 bits (the reduced range PyTorch uses on CPUs without VNNI), output range calibrated once."""

    def __init__(self, m, out_range):
        super().__init__()
        import torch.ao.nn.quantized as nnq
        w = m.weight.detach().float()
        self.conv = isinstance(m, nn.Conv2d)
        if self.conv:
            self.q = nnq.Conv2d(m.in_channels, m.out_channels, m.kernel_size, m.stride, m.padding, bias=m.bias is not None)
        else:
            self.q = nnq.Linear(m.in_features, m.out_features, bias_=m.bias is not None)
        qw = torch.quantize_per_channel(w, w.abs().amax(dim=tuple(range(1, w.dim()))) / 127 + 1e-8,
                                        torch.zeros(w.shape[0], dtype=torch.long), 0, torch.qint8)
        self.q.set_weight_bias(qw, None if m.bias is None else m.bias.detach().float())
        lo, hi = min(out_range[0], 0.0), max(out_range[1], 0.0)
        self.q.scale = max((hi - lo) / 255, 1e-8)
        self.q.zero_point = int(min(max(round(-lo / self.q.scale), 0), 255))

    def forward(self, x):
        scale, zp = act_quant(x, 127)
        if self.conv:
            xq = torch.quantize_per_tensor(x.contiguous(memory_format=torch.channels_last), scale, zp, torch.quint8)
            return self.q(xq).dequantize().contiguous()
        shape = x.shape
        y = self.q(torch.quantize_per_tensor(x.reshape(-1, shape[-1]).contiguous(), scale, zp, torch.quint8))
        return y.dequantize().view(*shape[:-1], -1)

def e2e(args):
    """(c) The whole model timed with the layers replaced: fp32; INT8 everywhere (binarizable layers in PyTorch INT8);
    ours (1-bit layers of mix_hr with the W1A8 lookup-table kernel, kept layers in PyTorch INT8). VAE and the other
    layers in fp32 in all three (the W8A8 model keeps the VAE in full precision). Weights: those of FreqOrtho-SR,
    binarized where ours computes at 1 bit (the time does not depend on the values)."""

    import train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.quantized.engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    model, prompt = load_model(args.sd_path, args.base)
    stem = train.stems(args.data_dir)[-1]   # a validation image of train.py, real activation ranges
    lq_dir = "lr" if args.base == "adcsr" else "sr_bicubic"
    lq = train.PairedSet(args.data_dir, [stem], lq_dir=lq_dir)[0]["lq"][None]
    run = runner(model, prompt, lq)
    layers = dict(binarizable(model.unet))
    ranges, handles = {}, []
    for name, m in layers.items():
        def hook(mod, inp, outp, name=name):
            lo, hi = torch.aminmax(outp)
            ranges[name] = (lo.item(), hi.item())
        handles.append(m.register_forward_hook(hook))
    run()
    for h in handles:
        h.remove()
    keep = {n for n in layers if position_group(n) in MIX_HR_KEEP}
    int8 = {n: Int8(m, ranges[n]) for n, m in layers.items()}
    w1 = {n: W1A8(m) for n, m in layers.items() if n not in keep}
    configs = {"fp32": {n: None for n in layers}, "int8": int8,
               "ours": {n: int8[n] if n in keep else w1[n] for n in layers}}
    result = {"threads": args.threads, "base": args.base, "size": SIZE, "image": stem, "reps": args.reps, "layers_1bit": len(w1),
              "layers_int8_kept": len(keep), "configs": {}}
    for name, modules in configs.items():
        for n, m in modules.items():   # the forward of the layer, the module stays (the LoRA wrappers read it)
            if m is None:
                layers[n].__dict__.pop("forward", None)
            else:
                layers[n].forward = m.forward
        run()   # warm-up
        times = [run() for _ in range(args.reps)]
        stages = {k: statistics.median(t[k] for t in times) for k in times[0]}
        result["configs"][name] = {"stages_s": stages, "all_runs_s": times, "total_s": sum(stages.values()),
                                   "finite": bool(torch.isfinite(run.image).all())}
        print(f"{name}: " + ", ".join(f"{k} {v:.3f} s" for k, v in stages.items()), flush=True)
    errors = []
    for m in w1.values():
        m.check = errors
    run()
    result["w1_check"] = {"layers": len(errors), "max_rel_err": max(errors), "mean_rel_err": sum(errors) / len(errors)}
    print(f"W1A8 against fp32 on the same quantized input: max relative error {max(errors):.2e} over {len(errors)} calls")
    (out / f"e2e_{args.threads}.json").write_text(json.dumps(result, indent=1) + "\n")

# ---------------------------------------------------------------- report

def summarize(pipe, lay):
    """Sums per stage and role, the projections and the ratio of the rule, for one thread count."""

    ctx = {}
    for l in pipe["layers"].values():
        k = (l["stage"], l["role"])
        ctx[k] = ctx.get(k, 0.0) + l["ctx_s"]
    iso = {}
    for r in lay["layers"]:
        for name in r["names"]:   # layers of the same shape can sit in different stages (VAE encoder and decoder)
            stage = pipe["layers"][name]["stage"]
            for kind in ("fp32", "int8", "i8", "w1u", "w1lut", "w1", "im2col"):
                if kind in r:
                    k = (stage, r["role"], kind)
                    iso[k] = iso.get(k, 0.0) + r[kind]
    st = pipe["stages_s"]
    g = lambda *k: iso.get(k, 0.0)
    replaced = ctx.get(("unet", "binary"), 0.0) + ctx.get(("unet", "kept"), 0.0)
    unet_int8 = st["unet"] - replaced + g("unet", "binary", "int8") + g("unet", "kept", "int8")
    unet_ours = st["unet"] - replaced + g("unet", "binary", "w1") + g("unet", "kept", "int8")
    vae = {s: st[s] - ctx.get((s, "vae"), 0.0) + g(s, "vae", "int8") for s in ("vae_enc", "vae_dec")}
    return {"stages": st, "ctx": ctx, "iso": iso, "unet_int8": unet_int8, "unet_ours": unet_ours, "vae_int8": vae,
            "total_fp32": sum(st.values()),
            "total_int8": st["features"] + unet_int8 + vae["vae_enc"] + vae["vae_dec"],
            "total_ours": st["features"] + unet_ours + vae["vae_enc"] + vae["vae_dec"],
            "ratio": g("unet", "binary", "int8") / g("unet", "binary", "w1"),
            "ratio_own": g("unet", "binary", "i8") / g("unet", "binary", "w1")}

def report(args):
    out = Path(args.out)
    threads = sorted(int(p.stem.split("_")[1]) for p in out.glob("layers_*.json")
                     if (out / f"pipeline_{p.stem.split('_')[1]}.json").exists())
    if not threads:
        raise SystemExit(f"no pipeline_<t>.json + layers_<t>.json pair in {out}")
    ratio = None
    for t in threads:
        s = summarize(json.loads((out / f"pipeline_{t}.json").read_text()), json.loads((out / f"layers_{t}.json").read_text()))
        st, iso, ctx = s["stages"], s["iso"], s["ctx"]
        print(f"======== {t} threads, image {SIZE} x {SIZE}")
        print("measured fp32 (s): " + ", ".join(f"{k} {v:.3f}" for k, v in st.items()) + f", total {s['total_fp32']:.3f}")
        print(f"{'stage / role':18s} {'ctx fp32':>9s} {'fp32':>8s} {'INT8':>8s} {'our i8':>8s} {'W1 unp':>8s} {'W1 lut':>8s} {'W1 best':>8s}")
        for stage, role in (("unet", "binary"), ("unet", "kept"), ("unet", "other"), ("vae_enc", "vae"), ("vae_dec", "vae")):
            cells = [f"{ctx.get((stage, role), 0.0):9.3f}"] + [
                f"{iso[(stage, role, k)]:8.3f}" if (stage, role, k) in iso else f"{'-':>8s}"
                for k in ("fp32", "int8", "i8", "w1u", "w1lut", "w1")]
            print(f"{stage + ' / ' + role:18s} " + " ".join(cells))
        print(f"UNet (s): fp32 {st['unet']:.3f}, INT8 everywhere {s['unet_int8']:.3f}, ours W1A8 + INT8 {s['unet_ours']:.3f}")
        print(f"VAE INT8 (s): encoder {s['vae_int8']['vae_enc']:.3f}, decoder {s['vae_int8']['vae_dec']:.3f}")
        print(f"pipeline (s): fp32 {s['total_fp32']:.3f}, INT8 everywhere {s['total_int8']:.3f}, ours {s['total_ours']:.3f}"
              f" (ours vs INT8: {s['total_int8'] / s['total_ours']:.2f}x, vs fp32: {s['total_fp32'] / s['total_ours']:.2f}x)")
        print(f"1-bit layers: INT8 PyTorch / W1A8 = {s['ratio']:.2f}x, our INT8 / W1A8 = {s['ratio_own']:.2f}x")
        ratio = s["ratio"]
    print(f"rule (at {threads[-1]} threads): INT8 / W1A8 on the 1-bit layers {ratio:.2f}x -> "
          + ("PASSED (a full kernel is worth writing)" if ratio >= 1.5 else "FAILED (the 1-bit weights save memory, not time)"))
    for f in sorted(out.glob("e2e_*.json"), key=lambda f: int(f.stem.split("_")[1])):
        e = json.loads(f.read_text())
        c = e["configs"]
        print(f"======== measured end to end, {e['threads']} threads ({e['layers_1bit']} 1-bit layers W1A8, "
              f"{e['layers_int8_kept']} kept layers INT8; W1A8 check: max relative error {e['w1_check']['max_rel_err']:.1e})")
        print(f"{'config':6s} " + " ".join(f"{k:>9s}" for k in c["fp32"]["stages_s"]) + f" {'total':>9s}")
        for name, x in c.items():
            print(f"{name:6s} " + " ".join(f"{v:9.3f}" for v in x["stages_s"].values()) + f" {x['total_s']:9.3f}"
                  + ("" if x["finite"] else "  (non-finite output)"))
        u = {k: c[k]["stages_s"]["unet"] for k in c}
        print(f"UNet: ours {u['fp32'] / u['ours']:.2f}x fp32, {u['int8'] / u['ours']:.2f}x INT8; pipeline: ours "
              f"{c['fp32']['total_s'] / c['ours']['total_s']:.2f}x fp32, {c['int8']['total_s'] / c['ours']['total_s']:.2f}x INT8")
        if e.get("base") == "adcsr" and e["threads"] == 1:
            r = c["int8"]["total_s"] / c["ours"]["total_s"]
            print(f"AdcSR rule (e2e, 1 thread): pipeline INT8 everywhere / ours {r:.2f}x -> "
                  + ("PASSED (real speed-up of our kernel on the AdcSR variant)" if r >= 1.3 else "FAILED"))

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("pipeline")
    la = sub.add_parser("layers")
    ee = sub.add_parser("e2e")
    rep = sub.add_parser("report")
    for s in (pi, la, ee):
        s.add_argument("--threads", type=int, required=True)
    for s in (pi, ee):
        s.add_argument("--base", choices=["freqortho", "adcsr"], default="freqortho")
        s.add_argument("--reps", type=int, default=3)
        s.add_argument("--sd_path", default="preset/models/stable-diffusion-2-1-base")
    ee.add_argument("--data_dir", default="preset/datasets/train_datasets/LSDIR")
    la.add_argument("--specs", default=None, help="pipeline_<t>.json with the layers (default: the newest in --out).")
    for s in (pi, la, ee, rep):
        s.add_argument("--out", default="preset/train_output/binary_speed")
    args = p.parse_args(argv)
    {"pipeline": pipeline, "layers": layers, "e2e": e2e, "report": report}[args.cmd](args)

if __name__ == "__main__":
    main()
