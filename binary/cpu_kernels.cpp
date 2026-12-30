// CPU kernels for the real-speed test of the binary UNet (binary/cpu_speed.py, roadmap: binary-speed).
// AVX2, threads of the PyTorch intra-op pool (torch.set_num_threads). Integer products only, no scales: the test
// times the matrix products; the scales and the activation quantization are the same for INT8 and W1A8.
//
// C[m][n] = sum_k A[m][k] * w[n][k], A: uint8 activations [M][K]; K a multiple of 32 (padded with zeros by the caller).
//   gemm_i8      w int8 [N][K], N a multiple of 4: our INT8 kernel (maddubs), the reference with the same tiling.
//   gemm_w1u     w = +1 / -1 packed as bits [N][K/8] (bit set: -1; bit i of byte b is k = 8b + i), N a multiple of 4:
//                for each 4 output channels the signs are unpacked to int8 once, then the INT8 kernel. Reads 8x fewer
//                weight bytes, the same arithmetic.
//   gemm_w1lut   w = +1 / -1 as 4-bit indices [N/32][K/4][16] (byte t: low nibble channel 32b + t, high nibble
//                channel 32b + 16 + t; bit i of a nibble: sign of k = 4j + i), N a multiple of 32: tables of the 16
//                signed sums of each 4 activations (per row), then one byte shuffle looks up 32 channels at once
//                (lookup-table method of T-MAC / bitnet.cpp): 4 products become one lookup and one add.
//   im2col_u8    x uint8 [H][W][C] (channels last) -> [Ho*Wo][K], K = roundup(k*k*C, 32), borders = pad_value.

#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>
#include <cstring>
#include <vector>

static inline int32_t hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// C[rows][4] += A[rows][kc] . w[4][kc]^T; A at row stride lda, w at row stride ldw, C at row stride ldc.
static void micro_i8(const uint8_t* A, int64_t lda, int64_t rows, int64_t kc, const int8_t* w, int64_t ldw,
                     int32_t* C, int64_t ldc) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    int64_t m = 0;
    for (; m + 2 <= rows; m += 2) {
        const uint8_t *a0 = A + m * lda, *a1 = a0 + lda;
        __m256i c00 = _mm256_setzero_si256(), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
        for (int64_t k = 0; k < kc; k += 32) {
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(a1 + k));
            __m256i v;
            v = _mm256_loadu_si256((const __m256i*)(w0 + k));
            c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v), ones));
            c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v), ones));
            v = _mm256_loadu_si256((const __m256i*)(w1 + k));
            c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v), ones));
            c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v), ones));
            v = _mm256_loadu_si256((const __m256i*)(w2 + k));
            c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v), ones));
            c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v), ones));
            v = _mm256_loadu_si256((const __m256i*)(w3 + k));
            c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v), ones));
            c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v), ones));
        }
        int32_t* r0 = C + m * ldc;
        int32_t* r1 = r0 + ldc;
        r0[0] += hsum(c00); r0[1] += hsum(c01); r0[2] += hsum(c02); r0[3] += hsum(c03);
        r1[0] += hsum(c10); r1[1] += hsum(c11); r1[2] += hsum(c12); r1[3] += hsum(c13);
    }
    for (; m < rows; ++m) {
        const uint8_t* a0 = A + m * lda;
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
        for (int64_t k = 0; k < kc; k += 32) {
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i*)(w0 + k))), ones));
            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i*)(w1 + k))), ones));
            c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i*)(w2 + k))), ones));
            c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_loadu_si256((const __m256i*)(w3 + k))), ones));
        }
        int32_t* r0 = C + m * ldc;
        r0[0] += hsum(c0); r0[1] += hsum(c1); r0[2] += hsum(c2); r0[3] += hsum(c3);
    }
}

static void check(const torch::Tensor& t, at::ScalarType type, int64_t dim, const char* what) {
    TORCH_CHECK(t.scalar_type() == type && t.dim() == dim && t.is_contiguous() && t.device().is_cpu(), what);
}

// Signs of 4 output channels (bits at row stride ldb bytes), kc of them from bit 0, as int8 +1 / -1 rows of kc.
static void unpack4(const uint8_t* bits, int64_t ldb, int64_t kc, int8_t* out) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i mask = _mm256_set1_epi64x(0x8040201008040201LL);
    const __m256i one = _mm256_set1_epi8(1);
    for (int c = 0; c < 4; ++c) {
        const uint8_t* src = bits + c * ldb;
        int8_t* dst = out + c * kc;
        for (int64_t k = 0; k < kc; k += 32) {
            int32_t b;
            std::memcpy(&b, src + k / 8, 4);
            __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(b), shuf);
            v = _mm256_cmpeq_epi8(_mm256_and_si256(v, mask), mask);   // 0xff where the bit is set
            _mm256_storeu_si256((__m256i*)(dst + k), _mm256_or_si256(v, one));   // -1 where set, +1 elsewhere
        }
    }
}

// Blocking of the INT8 kernels: tasks of MBK rows x a chunk of output channels, K in blocks of KC (the block of A,
// MBK x KC bytes, stays in L2 while the chunk's channels go by); the weights are read once per block of rows.
static const int64_t MBK = 32, KC = 4096;

static int64_t chunk(int64_t blocks_m, int64_t units, int64_t start) {
    int64_t threads = at::get_num_threads(), c = std::min(start, units);
    while (c > 1 && blocks_m * ((units + c - 1) / c) < 2 * threads) c = (c + 1) / 2;
    return std::max<int64_t>(c, 1);
}

template <bool BITS>
static torch::Tensor gemm_blocked(const torch::Tensor& A, const uint8_t* w, int64_t N) {
    int64_t M = A.size(0), K = A.size(1);
    auto C = torch::zeros({M, N}, torch::kInt32);
    const uint8_t* a = A.data_ptr<uint8_t>();
    int32_t* c = C.data_ptr<int32_t>();
    int64_t MB = (M + MBK - 1) / MBK, NB4 = N / 4, NCH = chunk(MB, NB4, 16), NC = (NB4 + NCH - 1) / NCH;
    at::parallel_for(0, MB * NC, 1, [&](int64_t tb, int64_t te) {
        std::vector<int8_t> buf(BITS ? 4 * KC : 0);
        for (int64_t task = tb; task < te; ++task) {
            int64_t m0 = (task / NC) * MBK, rows = std::min(MBK, M - m0);
            int64_t n0 = (task % NC) * NCH, n1 = std::min(NB4, n0 + NCH);
            for (int64_t k0 = 0; k0 < K; k0 += KC) {
                int64_t kc = std::min(KC, K - k0);
                for (int64_t nb = n0; nb < n1; ++nb) {
                    const int8_t* wp;
                    int64_t ldw;
                    if (BITS) {
                        unpack4(w + nb * 4 * (K / 8) + k0 / 8, K / 8, kc, buf.data());
                        wp = buf.data();
                        ldw = kc;
                    } else {
                        wp = (const int8_t*)w + nb * 4 * K + k0;
                        ldw = K;
                    }
                    micro_i8(a + m0 * K + k0, K, rows, kc, wp, ldw, c + m0 * N + nb * 4, N);
                }
            }
        }
    });
    return C;
}

torch::Tensor gemm_i8(torch::Tensor A, torch::Tensor w) {
    check(A, at::kByte, 2, "A: contiguous uint8 [M][K]");
    check(w, at::kChar, 2, "w: contiguous int8 [N][K]");
    TORCH_CHECK(A.size(1) % 32 == 0 && w.size(1) == A.size(1) && w.size(0) % 4 == 0, "K % 32, N % 4");
    return gemm_blocked<false>(A, (const uint8_t*)w.data_ptr<int8_t>(), w.size(0));
}

torch::Tensor gemm_w1u(torch::Tensor A, torch::Tensor bits) {
    check(A, at::kByte, 2, "A: contiguous uint8 [M][K]");
    check(bits, at::kByte, 2, "bits: contiguous uint8 [N][K/8]");
    TORCH_CHECK(A.size(1) % 32 == 0 && bits.size(1) == A.size(1) / 8 && bits.size(0) % 4 == 0, "K % 32, N % 4");
    return gemm_blocked<true>(A, bits.data_ptr<uint8_t>(), bits.size(0));
}

// Tables of one row for G groups of 4 activations from a: the 16 sums sum_i (bit i of p ? -a_i : a_i) as int16,
// stored as 16 low bytes then 16 high bytes, 32 bytes per group.
static void tables_row(const uint8_t* a, int64_t G, uint8_t* T) {
    const __m256i s0 = _mm256_setr_epi16(1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
    const __m256i s1 = _mm256_setr_epi16(1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1);
    const __m256i s2 = _mm256_setr_epi16(1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1);
    const __m256i s3 = _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i split = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                           0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int64_t j = 0; j < G; ++j) {
        const uint8_t* q = a + 4 * j;
        __m256i t = _mm256_sign_epi16(_mm256_set1_epi16(q[0]), s0);
        t = _mm256_add_epi16(t, _mm256_sign_epi16(_mm256_set1_epi16(q[1]), s1));
        t = _mm256_add_epi16(t, _mm256_sign_epi16(_mm256_set1_epi16(q[2]), s2));
        t = _mm256_add_epi16(t, _mm256_sign_epi16(_mm256_set1_epi16(q[3]), s3));
        t = _mm256_shuffle_epi8(t, split);           // per lane: 8 low bytes, 8 high bytes
        t = _mm256_permute4x64_epi64(t, 0xD8);       // 16 low bytes, 16 high bytes
        _mm256_storeu_si256((__m256i*)(T + 32 * j), t);
    }
}

// Tasks of MBL rows x a chunk of 32-channel blocks; the tables of the task's rows are built per block of KBG groups
// (they stay in L1/L2, never in memory) and serve every channel of the chunk; the indices are read once per MBL rows.
torch::Tensor gemm_w1lut(torch::Tensor A, torch::Tensor idx, int64_t N) {
    check(A, at::kByte, 2, "A: contiguous uint8 [M][K]");
    check(idx, at::kByte, 3, "idx: contiguous uint8 [N/32][K/4][16]");
    const int64_t R = 4, MBL = 16, KBG = 32;   // rows per inner step, rows per task, groups per int16 period
    int64_t M = A.size(0), K = A.size(1), G = K / 4, NB = N / 32;
    TORCH_CHECK(K % 32 == 0 && N % 32 == 0 && idx.size(0) == NB && idx.size(1) == G && idx.size(2) == 16, "shapes");
    int64_t MB = (M + MBL - 1) / MBL, NCB = chunk(MB, NB, NB), NC = (NB + NCB - 1) / NCB;
    auto C = torch::empty({M, N}, torch::kInt32);
    int32_t* c = C.data_ptr<int32_t>();
    const uint8_t* a = A.data_ptr<uint8_t>();
    const uint8_t* pi = idx.data_ptr<uint8_t>();
    at::parallel_for(0, MB * NC, 1, [&](int64_t tb, int64_t te) {
        std::vector<int32_t> acc(MBL * NCB * 32);
        std::vector<uint8_t> tab(MBL * KBG * 32);
        const __m128i low4 = _mm_set1_epi8(0x0f);
        for (int64_t task = tb; task < te; ++task) {
            int64_t m0 = (task / NC) * MBL, rows = std::min(MBL, M - m0), steps = (rows + R - 1) / R;
            int64_t b0 = (task % NC) * NCB, b1 = std::min(NB, b0 + NCB);
            std::fill(acc.begin(), acc.end(), 0);
            std::fill(tab.begin(), tab.end(), 0);   // rows past M: zero tables
            for (int64_t j0 = 0; j0 < G; j0 += KBG) {
                int64_t jn = std::min(KBG, G - j0);
                for (int64_t r = 0; r < rows; ++r) tables_row(a + (m0 + r) * K + 4 * j0, jn, tab.data() + r * KBG * 32);
                for (int64_t bb = b0; bb < b1; ++bb) {
                    const uint8_t* ip = pi + (bb * G + j0) * 16;
                    for (int64_t rs = 0; rs < steps; ++rs) {
                        __m256i lo[R], hi[R];
                        for (int r = 0; r < R; ++r) lo[r] = hi[r] = _mm256_setzero_si256();
                        const uint8_t* tp = tab.data() + rs * R * KBG * 32;
                        for (int64_t j = 0; j < jn; ++j) {
                            __m128i v = _mm_loadu_si128((const __m128i*)(ip + 16 * j));
                            __m256i ix = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), low4), _mm_and_si128(v, low4));
                            for (int r = 0; r < R; ++r) {
                                const uint8_t* t = tp + (r * KBG + j) * 32;
                                __m256i tl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)t));
                                __m256i th = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(t + 16)));
                                __m256i rl = _mm256_shuffle_epi8(tl, ix), rh = _mm256_shuffle_epi8(th, ix);
                                lo[r] = _mm256_add_epi16(lo[r], _mm256_unpacklo_epi8(rl, rh));
                                hi[r] = _mm256_add_epi16(hi[r], _mm256_unpackhi_epi8(rl, rh));
                            }
                        }
                        // lo: channels 0-7 (lane 0) and 16-23 (lane 1); hi: 8-15 and 24-31
                        for (int r = 0; r < R; ++r) {
                            int32_t* q = acc.data() + (rs * R + r) * NCB * 32 + (bb - b0) * 32;
                            __m256i* q0 = (__m256i*)q;
                            __m256i* q1 = (__m256i*)(q + 8);
                            __m256i* q2 = (__m256i*)(q + 16);
                            __m256i* q3 = (__m256i*)(q + 24);
                            _mm256_storeu_si256(q0, _mm256_add_epi32(_mm256_loadu_si256(q0), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo[r]))));
                            _mm256_storeu_si256(q1, _mm256_add_epi32(_mm256_loadu_si256(q1), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi[r]))));
                            _mm256_storeu_si256(q2, _mm256_add_epi32(_mm256_loadu_si256(q2), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo[r], 1))));
                            _mm256_storeu_si256(q3, _mm256_add_epi32(_mm256_loadu_si256(q3), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi[r], 1))));
                        }
                    }
                }
            }
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(c + (m0 + r) * N + b0 * 32, acc.data() + r * NCB * 32, (b1 - b0) * 32 * sizeof(int32_t));
        }
    });
    return C;
}

torch::Tensor im2col_u8(torch::Tensor x, int64_t k, int64_t stride, int64_t pad, int64_t pad_value) {
    check(x, at::kByte, 3, "x: contiguous uint8 [H][W][C]");
    int64_t H = x.size(0), W = x.size(1), Cin = x.size(2);
    int64_t Ho = (H + 2 * pad - k) / stride + 1, Wo = (W + 2 * pad - k) / stride + 1;
    int64_t K = (k * k * Cin + 31) / 32 * 32;
    auto out = torch::zeros({Ho * Wo, K}, torch::kByte);
    const uint8_t* px = x.data_ptr<uint8_t>();
    uint8_t* po = out.data_ptr<uint8_t>();
    at::parallel_for(0, Ho, 1, [&](int64_t b, int64_t e) {
        for (int64_t y = b; y < e; ++y)
            for (int64_t xo = 0; xo < Wo; ++xo) {
                uint8_t* row = po + (y * Wo + xo) * K;
                for (int64_t ky = 0; ky < k; ++ky)
                    for (int64_t kx = 0; kx < k; ++kx) {
                        int64_t iy = y * stride + ky - pad, ix = xo * stride + kx - pad;
                        uint8_t* dst = row + (ky * k + kx) * Cin;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) std::memset(dst, (int)pad_value, Cin);
                        else std::memcpy(dst, px + (iy * W + ix) * Cin, Cin);
                    }
            }
    });
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_i8", &gemm_i8);
    m.def("gemm_w1u", &gemm_w1u);
    m.def("gemm_w1lut", &gemm_w1lut);
    m.def("im2col_u8", &im2col_u8);
}
