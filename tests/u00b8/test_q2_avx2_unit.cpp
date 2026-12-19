// test_q2_avx2_unit.cpp - unit u00b8180aa2: tests for the 6 ported definitions in src/kernels/cpu/q2_avx2.cpp.
// Built with -mavx2 -mf16c -mfma.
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

// ---- test 1: h2f - half-to-float conversion via _cvtsh_ss ----
static int test_h2f() {
    // 0x3C00 = 1.0 in IEEE 754 half-precision
    uint16_t one_h = 0x3C00;
    uint8_t buf[2];
    std::memcpy(buf, &one_h, 2);
    // The reference h2f is an anonymous-namespace inline in q2_avx2.cpp; we test it
    // indirectly through row_multi which calls h2f(load_u16(blk)) for the scale.
    // For a direct validation of the f16c path, use _cvtsh_ss here.
    float v = _cvtsh_ss(one_h);
    if (std::fabs(v - 1.0f) > 1e-6f) { printf("FAIL h2f: expected 1.0, got %f\n", v); return 1; }
    // 0x4000 = 2.0
    v = _cvtsh_ss(0x4000);
    if (std::fabs(v - 2.0f) > 1e-6f) { printf("FAIL h2f: expected 2.0, got %f\n", v); return 1; }
    // 0x0000 = 0.0
    v = _cvtsh_ss(0x0000);
    if (v != 0.0f) { printf("FAIL h2f: expected 0.0, got %f\n", v); return 1; }
    printf("  h2f: PASS\n");
    return 0;
}

// ---- test 2: unpack64 - 16 code bytes to 64 two-bit values ----
static int test_unpack64() {
    // Build 16 code bytes where byte k = k (0..15).
    // Value i of the block is at byte i/4, bit 2*(i%4): code = (byte >> (2*(i%4))) & 3.
    uint8_t codes16[16];
    for (int k = 0; k < 16; ++k) codes16[k] = (uint8_t)k;

    uint8_t out[64];
    unpack64(codes16, out);

    int bad = 0;
    for (int i = 0; i < 64; ++i) {
        uint8_t expected = (codes16[i / 4] >> (2 * (i % 4))) & 3;
        if (out[i] != expected) {
            printf("FAIL unpack64: out[%d] = %u, expected %u\n", i, out[i], expected);
            ++bad;
        }
    }
    if (bad) return 1;
    printf("  unpack64: PASS\n");
    return 0;
}

// ---- test 3: row_multi - multi-token row dot product ----
static int test_row_multi() {
    // 2 blocks, 2 tokens. Each block = 18 bytes: fp16 scale (2) + 16 code bytes.
    const uint32_t nb = 2;
    const uint32_t n_tok = 2;
    uint8_t row[nb * BLOCK_BYTES];
    std::memset(row, 0, sizeof(row));

    // Set scale of block 0 to 1.0h (0x3C00), block 1 to 0.5h (0x3800)
    uint16_t s0 = 0x3C00, s1 = 0x3800;
    std::memcpy(row + 0, &s0, 2);
    std::memcpy(row + BLOCK_BYTES, &s1, 2);
    // Codes: all zero -> dot products are zero -> result is zero
    // (codes contribute c*x, correction -hx, so for c=0 and hx=0 -> 0)

    // Activation: 128 int8 values (2 blocks * 64 values), all 1
    const uint32_t n_vals = nb * BLOCK_VALUES;
    int8_t q[2][n_vals];
    std::memset(q, 1, sizeof(q));

    // 4 chunks per token (2 blocks * 2 chunks/block)
    const uint32_t n_chunks_total = 2 * nb;
    float xd[2][n_chunks_total];
    int32_t hx[2][n_chunks_total];
    for (uint32_t t = 0; t < n_tok; ++t)
        for (uint32_t c = 0; c < n_chunks_total; ++c) {
            xd[t][c] = 1.0f;
            hx[t][c] = 32;  // sum of 32 ones
        }

    float out[2] = {999.f, 999.f};
    row_multi(row, nb, n_tok, (const int8_t*)q, n_vals, (const float*)xd, (const int32_t*)hx, n_chunks_total, out);

    // All codes are 0, dot = 0, correction = -hx = -32, so result = scale * xd * (0 - 32) = -32 per chunk,
    // 2 chunks per block, 2 blocks -> acc = w0*(-32*2) + w1*(-32*2) = 1*(-64) + 0.5*(-64) = -96
    for (int t = 0; t < 2; ++t) {
        if (std::fabs(out[t] - (-96.0f)) > 0.5f) {
            printf("FAIL row_multi: out[%d] = %f, expected -96\n", t, out[t]);
            return 1;
        }
    }
    printf("  row_multi: PASS\n");
    return 0;
}

// ---- test 4: rows - single-token row range ----
static int test_rows() {
    const uint32_t nb = 1;
    const uint32_t n_rows = 3;
    uint8_t w[n_rows * nb * BLOCK_BYTES];
    std::memset(w, 0, sizeof(w));

    // Set all scales to 1.0h
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint16_t s = 0x3C00;
        std::memcpy(w + r * nb * BLOCK_BYTES, &s, 2);
    }

    int8_t q[64];
    std::memset(q, 0, sizeof(q));  // all zero activations

    float xd[2] = {1.0f, 1.0f};
    int32_t hx[2] = {0, 0};  // sum of zeros
    float out[3] = {999.f, 999.f, 999.f};

    rows(w, 0, n_rows, nb, q, xd, hx, out);

    // codes=0, q=0 -> dot=0, hx=0 -> result = 0 per row
    for (uint32_t r = 0; r < n_rows; ++r) {
        if (std::fabs(out[r]) > 1e-6f) {
            printf("FAIL rows: out[%u] = %f, expected 0\n", r, out[r]);
            return 1;
        }
    }
    printf("  rows: PASS\n");
    return 0;
}

// ---- test 5: q2_0_gguf_rows_multi_avx2 - multi-token multi-row ----
static int test_q2_0_gguf_rows_multi_avx2() {
    const uint32_t nb = 1, n_rows = 2, nt = 3;
    const uint32_t n_vals = nb * BLOCK_VALUES;
    const uint32_t n_ch = 2 * nb;
    uint8_t w[n_rows * nb * BLOCK_BYTES];
    std::memset(w, 0, sizeof(w));
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint16_t s = 0x3C00;
        std::memcpy(w + r * nb * BLOCK_BYTES, &s, 2);
    }

    int8_t q[nt * n_vals];
    std::memset(q, 0, sizeof(q));

    float xd[nt * n_ch];
    int32_t hx[nt * n_ch];
    for (uint32_t i = 0; i < nt * n_ch; ++i) { xd[i] = 1.0f; hx[i] = 0; }

    float out[nt * n_rows];
    std::memset(out, 0, sizeof(out));

    q2_0_gguf_rows_multi_avx2(w, 0, n_rows, nb, nt, q, n_vals, xd, hx, n_ch, out, n_rows);

    // codes=0, q=0 -> all results are 0
    for (uint32_t i = 0; i < nt * n_rows; ++i) {
        if (std::fabs(out[i]) > 1e-6f) {
            printf("FAIL q2_0_gguf_rows_multi_avx2: out[%u] = %f, expected 0\n", i, out[i]);
            return 1;
        }
    }
    printf("  q2_0_gguf_rows_multi_avx2: PASS\n");
    return 0;
}

// ---- test 6: act_quant_q8_1_avx2 - activation quantizer ----
static int test_act_quant_q8_1_avx2() {
    // 64 floats (2 chunks of 32)
    const uint32_t n = 64;
    float x[n];
    for (uint32_t i = 0; i < n; ++i) x[i] = (float)(i) - 32.0f;  // range [-32, 31]

    int8_t q[n];
    float d[2];
    int32_t hx_out[2];

    act_quant_q8_1_avx2(x, n, q, d, hx_out);

    // Check scale: amax of chunk 0 is max(|-32|, |31-32+1|,...) = 32 (at i=0, x=-32)
    // d = amax / 127
    float expected_d0 = 32.0f / 127.0f;
    if (std::fabs(d[0] - expected_d0) > 1e-5f) {
        printf("FAIL act_quant: d[0] = %f, expected %f\n", d[0], expected_d0);
        return 1;
    }

    // Check all q values are in [-127, 127]
    for (uint32_t i = 0; i < n; ++i) {
        if (q[i] < -127 || q[i] > 127) {
            printf("FAIL act_quant: q[%u] = %d, out of range\n", i, q[i]);
            return 1;
        }
    }

    // Check hx = sum of codes per chunk
    for (int c = 0; c < 2; ++c) {
        int32_t sum = 0;
        for (int k = 0; k < 32; ++k) sum += q[c * 32 + k];
        if (hx_out[c] != sum) {
            printf("FAIL act_quant: hx[%d] = %d, expected sum = %d\n", c, hx_out[c], sum);
            return 1;
        }
    }
    printf("  act_quant_q8_1_avx2: PASS\n");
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
    if (rc == 0) printf("U00B8 Q2 AVX2 UNIT TESTS PASSED\n");
    else printf("U00B8 Q2 AVX2 UNIT TESTS FAILED\n");
    return rc;
}

