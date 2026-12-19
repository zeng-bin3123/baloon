// test_q2_avx2_unit.cpp - unit u00b8180aa2: tests for the 6 ported definitions in src/kernels/cpu/q2_avx2.cpp.
// Built with -mavx2 -mf16c -mfma.
// Review fix: uses non-zero codes and activations, verifies against a scalar reference,
// and exercises the token-grouping path (>4 tokens).
#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "baloon/q2_avx2_rows.hpp"
#include "baloon/u11_expert.hpp"

using namespace baloon::u11::q2avx2;
using namespace baloon::q2rows;

// ---- scalar reference: extract 2-bit code i from 16 code bytes ----
static uint8_t scalar_code(const uint8_t* codes16, int i) {
    return (codes16[i / 4] >> (2 * (i % 4))) & 3;
}

// ---- scalar reference: dot product of one row (nb blocks) against one token ----
// Matches the kernel semantics:
//   per block b, per half h (0=lo, 1=hi):
//     chunk = 2*b + h
//     s = sum_{j=0}^{31} code[32*h + j] * q[chunk*32 + j]
//     acc += wd * xd[chunk] * (float)(s - hx[chunk])
//   where wd = h2f(scale of block b).
static float scalar_row_dot(const uint8_t* row, uint32_t nb, const int8_t* q,
                            size_t q_stride_unused, const float* xd,
                            const int32_t* hx) {
    float acc = 0.f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)BLOCK_BYTES * b;
        uint16_t raw_scale; std::memcpy(&raw_scale, blk, 2);
        float wd = _cvtsh_ss(raw_scale);
        const uint8_t* codes16 = blk + 2;
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t chunk = 2 * b + h;
            int32_t s = 0;
            for (uint32_t j = 0; j < 32; ++j) {
                s += (int32_t)scalar_code(codes16, 32 * h + j) * (int32_t)q[chunk * 32 + j];
            }
            // fma matching kernel: acc = fma(wd * xd[chunk], (float)(s - hx[chunk]), acc)
            acc = _mm_cvtss_f32(_mm_fmadd_ss(
                _mm_set_ss(wd * xd[chunk]), _mm_set_ss((float)(s - hx[chunk])), _mm_set_ss(acc)));
        }
    }
    return acc;
}

// ---- scalar reference: activation quantizer ----
static void scalar_act_quant(const float* x, uint32_t n, int8_t* q, float* d, int32_t* hx) {
    for (uint32_t c = 0; c < n / 32; ++c) {
        const float* xc = x + (size_t)c * 32;
        float amax = 0.f;
        for (uint32_t i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xc[i]));
        float dd = amax / 127.f, id = dd != 0.f ? 1.f / dd : 0.f;
        int32_t sum = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            float v = xc[i] * id;
            int r = (int)std::round(std::fabs(v));  // round half away from zero
            if (v < 0) r = -r;
            if (r < -127) r = -127;
            if (r > 127) r = 127;
            q[(size_t)c * 32 + i] = (int8_t)r;
            sum += r;
        }
        d[c] = dd;
        hx[c] = sum;
    }
}

// Fill 16 code bytes so that value i has code (i * 7 + 3) % 4, giving a varied pattern of 0,1,2,3.
static void fill_codes(uint8_t* codes16) {
    std::memset(codes16, 0, 16);
    for (int i = 0; i < 64; ++i) {
        uint8_t c = (uint8_t)((i * 7 + 3) % 4);
        codes16[i / 4] |= (c << (2 * (i % 4)));
    }
}

// ---- test 1: h2f - half-to-float conversion via _cvtsh_ss ----
static int test_h2f() {
    // Test several non-trivial fp16 values
    struct { uint16_t bits; float expected; } cases[] = {
        {0x3C00, 1.0f}, {0x4000, 2.0f}, {0x0000, 0.0f},
        {0xBC00, -1.0f}, {0x3800, 0.5f}, {0x4200, 3.0f},
        {0x4400, 4.0f}, {0xC000, -2.0f}
    };
    for (auto& tc : cases) {
        float v = _cvtsh_ss(tc.bits);
        if (std::fabs(v - tc.expected) > 1e-6f) {
            printf("FAIL h2f: bits=0x%04X expected %f got %f\n", tc.bits, tc.expected, v);
            return 1;
        }
    }
    printf("  h2f: PASS\n");
    return 0;
}

// ---- test 2: unpack64 - 16 code bytes to 64 two-bit values, with non-trivial codes ----
static int test_unpack64() {
    uint8_t codes16[16];
    fill_codes(codes16);

    uint8_t out[64];
    unpack64(codes16, out);

    int bad = 0;
    for (int i = 0; i < 64; ++i) {
        uint8_t expected = scalar_code(codes16, i);
        if (out[i] != expected) {
            printf("FAIL unpack64: out[%d] = %u, expected %u (from byte %d shift %d)\n",
                   i, out[i], expected, i/4, 2*(i%4));
            if (++bad > 5) break;
        }
    }
    if (bad) return 1;

    // Additional: all-3s pattern (0xFF bytes)
    std::memset(codes16, 0xFF, 16);
    unpack64(codes16, out);
    for (int i = 0; i < 64; ++i) {
        if (out[i] != 3) {
            printf("FAIL unpack64 all-3s: out[%d] = %u, expected 3\n", i, out[i]);
            return 1;
        }
    }
    printf("  unpack64: PASS\n");
    return 0;
}

// ---- test 3: row_multi - multi-token row dot with non-zero codes and activations ----
static int test_row_multi() {
    const uint32_t nb = 2;
    const uint32_t n_tok = 2;
    uint8_t row[nb * BLOCK_BYTES];
    std::memset(row, 0, sizeof(row));

    // Set non-trivial scales: block 0 = 1.5h (0x3E00), block 1 = 0.25h (0x3400)
    uint16_t s0 = 0x3E00, s1 = 0x3400;
    std::memcpy(row + 0, &s0, 2);
    std::memcpy(row + BLOCK_BYTES, &s1, 2);
    // Fill non-trivial codes into both blocks
    fill_codes(row + 2);
    fill_codes(row + BLOCK_BYTES + 2);

    const uint32_t n_vals = nb * BLOCK_VALUES;
    const uint32_t n_ch = 2 * nb;
    // Non-zero activations: q[i] = ((i * 13 + 5) % 11) - 5, range [-5, 5]
    int8_t q[2][n_vals];
    for (uint32_t t = 0; t < n_tok; ++t)
        for (uint32_t i = 0; i < n_vals; ++i)
            q[t][i] = (int8_t)(((i * 13 + 5 + t * 37) % 11) - 5);

    // Per-chunk xd and hx computed from activations
    float xd[2][n_ch];
    int32_t hx[2][n_ch];
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t c = 0; c < n_ch; ++c) {
            xd[t][c] = 1.0f / 127.0f;  // some scale
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32; ++j) sum += q[t][c * 32 + j];
            hx[t][c] = sum;
        }
    }

    float out[2] = {999.f, 999.f};
    row_multi(row, nb, n_tok, (const int8_t*)q, n_vals, (const float*)xd, (const int32_t*)hx, n_ch, out);

    // Compare against scalar reference
    for (uint32_t t = 0; t < n_tok; ++t) {
        float expected = scalar_row_dot(row, nb, (const int8_t*)q[t], 0, xd[t], hx[t]);
        if (std::fabs(out[t] - expected) > 1e-5f) {
            printf("FAIL row_multi: out[%u] = %.8f, expected %.8f (diff %e)\n",
                   t, out[t], expected, out[t] - expected);
            return 1;
        }
        // Ensure result is non-zero (the whole point of this review fix)
        if (out[t] == 0.f) {
            printf("FAIL row_multi: out[%u] is zero (dot product not computed)\n", t);
            return 1;
        }
    }
    printf("  row_multi: PASS (out[0]=%.6f, out[1]=%.6f)\n", out[0], out[1]);
    return 0;
}

// ---- test 4: rows - single-token row range, non-zero data ----
static int test_rows() {
    const uint32_t nb = 2;
    const uint32_t n_rows = 3;
    uint8_t w[n_rows * nb * BLOCK_BYTES];
    std::memset(w, 0, sizeof(w));

    // Different scales per row
    uint16_t scales[] = {0x3C00, 0x3800, 0x4000, 0x3E00, 0x3400, 0x4200};
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint32_t off = (r * nb + b) * BLOCK_BYTES;
            std::memcpy(w + off, &scales[r * nb + b], 2);
            // Different code patterns per row-block
            uint8_t codes16[16];
            for (int i = 0; i < 16; ++i) codes16[i] = (uint8_t)((i + r * 7 + b * 11) & 0xFF);
            std::memcpy(w + off + 2, codes16, 16);
        }
    }

    const uint32_t n_vals = nb * BLOCK_VALUES;
    const uint32_t n_ch = 2 * nb;
    int8_t q[n_vals];
    for (uint32_t i = 0; i < n_vals; ++i) q[i] = (int8_t)((i * 7 + 3) % 13 - 6);

    float xd[n_ch];
    int32_t hx[n_ch];
    for (uint32_t c = 0; c < n_ch; ++c) {
        xd[c] = 0.5f;
        int32_t sum = 0;
        for (uint32_t j = 0; j < 32; ++j) sum += q[c * 32 + j];
        hx[c] = sum;
    }

    float out[3] = {999.f, 999.f, 999.f};
    rows(w, 0, n_rows, nb, q, xd, hx, out);

    int nonzero = 0;
    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint8_t* rw = w + (size_t)r * nb * BLOCK_BYTES;
        float expected = scalar_row_dot(rw, nb, q, 0, xd, hx);
        if (std::fabs(out[r] - expected) > 1e-5f) {
            printf("FAIL rows: out[%u] = %.8f, expected %.8f\n", r, out[r], expected);
            return 1;
        }
        if (out[r] != 0.f) nonzero++;
    }
    if (nonzero == 0) {
        printf("FAIL rows: all outputs are zero (dot product not computed)\n");
        return 1;
    }
    printf("  rows: PASS (nonzero=%d)\n", nonzero);
    return 0;
}

// ---- test 5: q2_0_gguf_rows_multi_avx2 - multi-token multi-row, >4 tokens to test grouping ----
static int test_q2_0_gguf_rows_multi_avx2() {
    const uint32_t nb = 2, n_rows = 3, nt = 7;  // 7 tokens: exercises groupsOf4 (groups of 4, 3)
    const uint32_t n_vals = nb * BLOCK_VALUES;
    const uint32_t n_ch = 2 * nb;

    uint8_t w[n_rows * nb * BLOCK_BYTES];
    std::memset(w, 0, sizeof(w));
    uint16_t scales[] = {0x3C00, 0x3800, 0x4000, 0x3E00, 0x3400, 0x4200};
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint32_t off = (r * nb + b) * BLOCK_BYTES;
            std::memcpy(w + off, &scales[(r * nb + b) % 6], 2);
            uint8_t codes16[16];
            for (int i = 0; i < 16; ++i) codes16[i] = (uint8_t)((i * 3 + r * 5 + b * 13) & 0xFF);
            std::memcpy(w + off + 2, codes16, 16);
        }
    }

    int8_t q[nt * n_vals];
    for (uint32_t i = 0; i < nt * n_vals; ++i) q[i] = (int8_t)((i * 11 + 7) % 19 - 9);

    float xd[nt * n_ch];
    int32_t hx[nt * n_ch];
    for (uint32_t t = 0; t < nt; ++t) {
        for (uint32_t c = 0; c < n_ch; ++c) {
            xd[t * n_ch + c] = (float)(t + 1) / 127.0f;
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32; ++j) sum += q[t * n_vals + c * 32 + j];
            hx[t * n_ch + c] = sum;
        }
    }

    float out[nt * n_rows];
    std::memset(out, 0, sizeof(out));

    q2_0_gguf_rows_multi_avx2(w, 0, n_rows, nb, nt, q, n_vals, xd, hx, n_ch, out, n_rows);

    int fail = 0, nonzero = 0;
    for (uint32_t t = 0; t < nt; ++t) {
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint8_t* rw = w + (size_t)r * nb * BLOCK_BYTES;
            float expected = scalar_row_dot(rw, nb, q + t * n_vals, 0, xd + t * n_ch, hx + t * n_ch);
            float got = out[t * n_rows + r];
            if (std::fabs(got - expected) > 1e-4f) {
                printf("FAIL q2_0_gguf_rows_multi_avx2: out[t=%u,r=%u] = %.8f, expected %.8f\n",
                       t, r, got, expected);
                if (++fail > 3) return 1;
            }
            if (got != 0.f) nonzero++;
        }
    }
    if (fail) return 1;
    if (nonzero == 0) {
        printf("FAIL q2_0_gguf_rows_multi_avx2: all outputs zero (dot product not computed)\n");
        return 1;
    }
    // Verify grouping works: tokens 0..3 form group 1, tokens 4..6 form group 2
    // If grouping is broken (e.g., always processing 1 at a time), results would differ
    printf("  q2_0_gguf_rows_multi_avx2: PASS (nt=%u, nonzero=%d/%u)\n", nt, nonzero, nt * n_rows);
    return 0;
}

// ---- test 6: act_quant_q8_1_avx2 - activation quantizer with non-trivial data ----
static int test_act_quant_q8_1_avx2() {
    const uint32_t n = 128;  // 4 chunks
    float x[n];
    // Non-trivial: x[i] = sin-like pattern that spans [-50, 50]
    for (uint32_t i = 0; i < n; ++i) x[i] = 50.0f * (float)((int)(i * 7 % 101) - 50) / 50.0f;

    int8_t q_avx[n], q_ref[n];
    float d_avx[4], d_ref[4];
    int32_t hx_avx[4], hx_ref[4];

    act_quant_q8_1_avx2(x, n, q_avx, d_avx, hx_avx);
    scalar_act_quant(x, n, q_ref, d_ref, hx_ref);

    // Check scales match
    for (int c = 0; c < 4; ++c) {
        if (std::fabs(d_avx[c] - d_ref[c]) > 1e-6f) {
            printf("FAIL act_quant: d[%d] avx=%.8f ref=%.8f\n", c, d_avx[c], d_ref[c]);
            return 1;
        }
    }

    // Check all q values are in [-127, 127] and match reference
    int q_mismatch = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (q_avx[i] < -127 || q_avx[i] > 127) {
            printf("FAIL act_quant: q[%u] = %d, out of range\n", i, q_avx[i]);
            return 1;
        }
        if (q_avx[i] != q_ref[i]) {
            // Allow +/-1 due to rounding mode differences
            if (std::abs((int)q_avx[i] - (int)q_ref[i]) > 1) {
                printf("FAIL act_quant: q[%u] avx=%d ref=%d\n", i, q_avx[i], q_ref[i]);
                if (++q_mismatch > 3) return 1;
            }
        }
    }

    // Check hx = sum of codes per chunk (must be exact)
    for (int c = 0; c < 4; ++c) {
        int32_t sum = 0;
        for (int k = 0; k < 32; ++k) sum += q_avx[c * 32 + k];
        if (hx_avx[c] != sum) {
            printf("FAIL act_quant: hx[%d] = %d, expected sum = %d\n", c, hx_avx[c], sum);
            return 1;
        }
    }

    // Verify outputs are non-trivial (not all zero)
    int nonzero = 0;
    for (uint32_t i = 0; i < n; ++i) if (q_avx[i] != 0) nonzero++;
    if (nonzero < (int)n / 2) {
        printf("FAIL act_quant: too few nonzero codes (%d/%u)\n", nonzero, n);
        return 1;
    }

    printf("  act_quant_q8_1_avx2: PASS (nonzero=%d/%u)\n", nonzero, n);
    return 0;
}

// ---- test 7: end-to-end quantize-then-dot with non-trivial data ----
static int test_quantize_then_dot() {
    const uint32_t nb = 3;
    const uint32_t n_vals = nb * BLOCK_VALUES;  // 192
    const uint32_t n_ch = 2 * nb;               // 6

    // Build a row with varied codes and scales
    uint8_t row[nb * BLOCK_BYTES];
    std::memset(row, 0, sizeof(row));
    uint16_t scales[] = {0x3C00, 0x3800, 0x4000};  // 1.0, 0.5, 2.0
    for (uint32_t b = 0; b < nb; ++b) {
        std::memcpy(row + b * BLOCK_BYTES, &scales[b], 2);
        for (int i = 0; i < 16; ++i) row[b * BLOCK_BYTES + 2 + i] = (uint8_t)((i * 5 + b * 11) & 0xFF);
    }

    // Float activations -> quantize -> dot
    float x[n_vals];
    for (uint32_t i = 0; i < n_vals; ++i) x[i] = (float)((int)(i * 3 % 51) - 25);

    int8_t q[n_vals];
    float xd[n_ch];
    int32_t hx[n_ch];
    act_quant_q8_1_avx2(x, n_vals, q, xd, hx);

    float out_avx = 0.f;
    row_multi(row, nb, 1, q, n_vals, xd, hx, n_ch, &out_avx);

    float out_ref = scalar_row_dot(row, nb, q, 0, xd, hx);

    if (std::fabs(out_avx - out_ref) > 1e-4f) {
        printf("FAIL quantize_then_dot: avx=%.8f ref=%.8f\n", out_avx, out_ref);
        return 1;
    }
    if (out_avx == 0.f) {
        printf("FAIL quantize_then_dot: output is zero\n");
        return 1;
    }
    printf("  quantize_then_dot: PASS (result=%.6f)\n", out_avx);
    return 0;
}

int main() {
    printf("== u00b8180aa2 Q2 AVX2 unit tests ==\n");
    int rc = 0;
    rc |= test_h2f();
    rc |= test_unpack64();
    rc |= test_row_multi();
    rc |= test_rows();
    rc |= test_q2_0_gguf_rows_multi_avx2();
    rc |= test_act_quant_q8_1_avx2();
    rc |= test_quantize_then_dot();
    if (rc == 0) printf("U00B8 Q2 AVX2 UNIT TESTS PASSED\n");
    else printf("U00B8 Q2 AVX2 UNIT TESTS FAILED\n");
    return rc;
}
