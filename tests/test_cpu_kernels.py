"""CPU kernels of the real-speed test (binary/cpu_kernels.cpp, binary/cpu_speed.py): INT8, W1A8 unpacked and W1A8 with
lookup tables give the exact integer product; im2col matches the reference; the projections of the report add up."""

import pytest
import torch
import torch.nn.functional as F

from binary import cpu_speed as cs

avx2 = pytest.mark.skipif("avx2" not in open("/proc/cpuinfo").read(), reason="needs AVX2")

def reference(A, s):
    return A.to(torch.int64) @ s.to(torch.int64).T

@avx2
@pytest.mark.parametrize("m, k, n", [(1, 32, 32), (3, 64, 64), (5, 96, 320), (9, 1280, 96), (64, 2048, 256),
                                     (37, 4096 + 160, 96), (18, 8192 + 32, 64)])
def test_kernels_give_the_exact_product(m, k, n):
    K = cs.kernels()
    gen = torch.Generator().manual_seed(m * k + n)
    A = torch.randint(0, 256, (m, k), generator=gen, dtype=torch.uint8)
    s = cs.random_signs(n, k, gen)
    ref = reference(A, s).to(torch.int32)
    assert torch.equal(K.gemm_i8(A, s), ref)
    assert torch.equal(K.gemm_w1u(A, cs.pack_bits(s)), ref)
    assert torch.equal(K.gemm_w1lut(A, cs.pack_idx(s), n), ref)

@avx2
def test_lut_extreme_activations_do_not_overflow():
    K = cs.kernels()
    A = torch.full((4, 4096), 255, dtype=torch.uint8)
    s = torch.ones(32, 4096, dtype=torch.int8)
    s[1] = -1
    out = K.gemm_w1lut(A, cs.pack_idx(s), 32)
    assert out[0, 0] == 255 * 4096 and out[0, 1] == -255 * 4096

@avx2
@pytest.mark.parametrize("k, stride, pad", [(3, 1, 1), (3, 2, 1), (1, 1, 0)])
def test_im2col_matches_unfold(k, stride, pad):
    K = cs.kernels()
    gen = torch.Generator().manual_seed(k + stride)
    x = torch.randint(0, 256, (7, 6, 5), generator=gen, dtype=torch.uint8)
    out = K.im2col_u8(x, k, stride, pad, 128)
    xf = F.pad(x.permute(2, 0, 1).float()[None], (pad,) * 4, value=128)
    cols = F.unfold(xf, k, stride=stride)[0]                  # [C*k*k][L], order (c, ky, kx)
    c = x.shape[2]
    cols = cols.view(c, k * k, -1).permute(2, 1, 0).reshape(cols.shape[1], -1)   # order (ky, kx, c)
    assert out.shape[1] % 32 == 0
    assert torch.equal(out[:, :k * k * c].float(), cols)
    assert not out[:, k * k * c:].any()

def test_pack_layouts():
    s = torch.ones(32, 8, dtype=torch.int8)
    s[0, 3] = -1     # channel 0, k 3: bit 3 of byte 0; group 0, bit 3 of channel 0's nibble
    s[17, 5] = -1    # channel 17, k 5: bit 5; group 1, bit 1 of the high nibble of byte 1
    bits, idx = cs.pack_bits(s), cs.pack_idx(s)
    assert bits[0, 0] == 8 and bits[17, 0] == 32 and bits.sum() == 40
    assert idx.shape == (1, 2, 16)
    assert idx[0, 0, 0] == 8 and idx[0, 1, 1] == 2 << 4 and idx.to(torch.int64).sum() == 8 + 32

def test_summary_projection_adds_up():
    pipe = {"stages_s": {"features": 0.1, "vae_enc": 2.0, "unet": 3.0, "vae_dec": 5.0}, "layers": {
        "unet.a": {"stage": "unet", "role": "binary", "ctx_s": 1.0},
        "unet.b": {"stage": "unet", "role": "kept", "ctx_s": 0.5},
        "unet.c": {"stage": "unet", "role": "other", "ctx_s": 0.2},
        "vae.decoder.x": {"stage": "vae_dec", "role": "vae", "ctx_s": 4.0},
        "vae.encoder.y": {"stage": "vae_enc", "role": "vae", "ctx_s": 1.5}}}
    lay = {"layers": [
        {"names": ["unet.a"], "role": "binary", "fp32": 0.9, "int8": 0.4, "i8": 0.5, "w1u": 0.3, "w1lut": 0.2, "w1": 0.2},
        {"names": ["unet.b"], "role": "kept", "fp32": 0.5, "int8": 0.2},
        {"names": ["vae.decoder.x", "vae.encoder.y"], "role": "vae", "fp32": 4.0, "int8": 1.0}]}
    s = cs.summarize(pipe, lay)
    assert s["unet_int8"] == pytest.approx(3.0 - 1.5 + 0.6)
    assert s["unet_ours"] == pytest.approx(3.0 - 1.5 + 0.4)
    assert s["vae_int8"]["vae_dec"] == pytest.approx(5.0 - 4.0 + 1.0)
    assert s["vae_int8"]["vae_enc"] == pytest.approx(2.0 - 1.5 + 1.0)
    assert s["ratio"] == pytest.approx(2.0) and s["ratio_own"] == pytest.approx(2.5)
    assert s["total_ours"] == pytest.approx(0.1 + 1.9 + 1.5 + 2.0)

@avx2
@pytest.mark.parametrize("layer, shape", [(torch.nn.Conv2d(64, 96, 3, 1, 1), (1, 64, 9, 7)),
                                          (torch.nn.Conv2d(64, 64, 3, 2, 1), (1, 64, 8, 8)),
                                          (torch.nn.Conv2d(96, 64, 1), (1, 96, 5, 5)),
                                          (torch.nn.Linear(80, 48), (2, 7, 80))])
def test_w1a8_layer_matches_fp32_on_the_quantized_input(layer, shape):
    torch.manual_seed(0)
    x = torch.randn(shape) * 2 + 0.3
    m = cs.W1A8(layer)
    m.check = []
    y = m(x)
    assert y.shape == layer(x).shape and m.check[0] < 1e-5

def test_int8_layer_is_close_to_fp32():
    torch.backends.quantized.engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    torch.manual_seed(0)
    for layer, x in ((torch.nn.Conv2d(32, 48, 3, 1, 1), torch.randn(1, 32, 8, 8)), (torch.nn.Linear(64, 32), torch.randn(3, 5, 64))):
        ref = layer(x).detach()
        y = cs.Int8(layer, (ref.min().item(), ref.max().item()))(x)
        assert y.shape == ref.shape and ((y - ref).norm() / ref.norm()).item() < 0.05
