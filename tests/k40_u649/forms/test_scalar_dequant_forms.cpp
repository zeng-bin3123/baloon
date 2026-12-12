// test_scalar_dequant_forms.cpp - every statement of the ScalarDequantizers theory module, over its full finite domains,
// plus element-for-element agreement of the form dequantizers with the production ones (artifact_dequant.hpp).
#include <cmath>
#include <random>
#include "baloon/artifact_dequant.hpp"
#include "baloon/forms/scalar_dequant_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;
namespace art = baloon::artifact;

static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (a == 0.f && b == 0.f); }

int main() {
    for (uint32_t h = 0; h < 65536; ++h) {                                   // fp16_fields_reassemble / _bounded, bf16_widen_*
        CHECK(fp16_sign(h) * 32768 + fp16_exp(h) * 1024 + fp16_man(h) == h);
        CHECK(fp16_sign(h) < 2 && fp16_exp(h) < 32 && fp16_man(h) < 1024);
        CHECK(bf16_widen_bits((uint16_t)h) / 65536 == h && bf16_widen_bits((uint16_t)h) % 65536 == 0);
    }
    for (uint32_t a = 0; a < 256; ++a) for (uint32_t b = 0; b < 256; ++b) {  // readU16_lt / readU16_low_byte
        uint8_t p[2] = {(uint8_t)a, (uint8_t)b}; CHECK(le_u16(p) % 256 == a); CHECK(le_u16(p) == art::read_u16(p));
    }
    for (uint32_t b = 0; b < 256; ++b) {
        for (uint32_t t = 0; t < 4; ++t) CHECK(q2_code(b, t) == b / (1u << (2 * t)) % 4);  // q2_shift_mask_eq_div_mod
        CHECK(q2_pack(q2_code(b, 0), q2_code(b, 1), q2_code(b, 2), q2_code(b, 3)) == b);   // q2_unpack_pack
        CHECK(nib_lo(b) < 16 && nib_hi(b) < 16 && nib_lo(b) + 16 * nib_hi(b) == b);        // nibble_split
        CHECK(nib_lo(b) % 16 + nib_hi(b) * 16 == b);                                          // k4_high_byte_split
    }
    for (uint32_t c = 0; c < 256; ++c) {                                     // q2_pack_unpack, q2Pack_lt
        uint32_t c0 = c & 3, c1 = (c >> 2) & 3, c2 = (c >> 4) & 3, c3 = c >> 6, p = q2_pack(c0, c1, c2, c3);
        CHECK(p < 256 && q2_code(p, 0) == c0 && q2_code(p, 1) == c1 && q2_code(p, 2) == c2 && q2_code(p, 3) == c3);
    }
    for (uint32_t c = 0; c < 4; ++c) CHECK(q2_symbol(c) >= -1 && q2_symbol(c) <= 2);  // q2Symbol_range / q2_value_set
    for (uint32_t n = 0; n < 16; ++n) CHECK(q4_sym(n) >= -8 && q4_sym(n) <= 7);      // q4Sym_range
    for (uint32_t n = 0; n < 16; ++n) for (uint32_t bit = 0; bit < 2; ++bit) CHECK(q5_val(n, bit) < 32);  // q5Val_lt
    for (uint32_t n = 0; n < 32; ++n) CHECK(q5_sym(n) >= -16 && q5_sym(n) <= 15);    // q5Sym_range
    for (int i = 0; i < 16; ++i) { CHECK(kCodebook16[i] == art::kvalues_iq4nl[i]); CHECK(kCodebook16[i] >= -127); }
    for (int i = 0; i < 15; ++i) CHECK(kCodebook16[i] < kCodebook16[i + 1]);       // kvalues_strictly_increasing
    for (uint32_t n = 0; n < 16; ++n) for (uint32_t hi = 0; hi < 4; ++hi) {          // q6k_code_range, q3k_scale_*
        CHECK(n + 16 * hi < 64 && q6k_symbol(n, hi) >= -32 && q6k_symbol(n, hi) <= 31);
        CHECK(q3k_scale(n, hi) >= -32 && q3k_scale(n, hi) <= 31);
    }
    for (uint32_t half = 0; half < 2; ++half) { for (uint32_t l = 0; l < 32; ++l) CHECK(8 * half + l / 16 + 6 < 16);
                                                for (uint32_t j = 0; j < 4; ++j) CHECK(4 * half + j < 8); }
    for (uint32_t sl = 0; sl < 256; ++sl) for (uint32_t sh = 0; sh < 65536; sh += 251) for (uint32_t ib = 0; ib < 8; ++ib)
        { CHECK(iq4xs_ls(sl, sh, ib) < 64); CHECK(ib / 2 < 4); }               // iq4xsLs_lt / iq4xs_scale_l_index
    CHECK(kQ2_0Bytes == 18 && kQ8_0Bytes == 34 && kQ4_0Bytes == 18 && kQ5_0Bytes == 22 && kQ6KBytes == 210 && kQ6KDOffset == 208);
    CHECK(kQ4KBytes == 144 && kQ4KQsOffset == 16 && kQ5KBytes == 176 && kQ5KQsOffset == 48 && kQ3KBytes == 110);
    CHECK(kQ3KScalesOffset == 96 && kQ3KDOffset == 108 && kIQ4XSBytes == 136 && (1 << 7) == 128);
    // unpack_scale_min_6bit: < 64 (scaleK4_lt / minK4_lt) and equal to the production get_scale_min_k4
    std::mt19937 g(6490);
    for (int it = 0; it < 20000; ++it) {
        uint8_t q[12]; for (auto& v : q) v = (uint8_t)g();
        for (int j = 0; j < 8; ++j) { uint8_t s, m, ps, pm; unpack_scale_min_6bit(j, q, &s, &m); art::get_scale_min_k4(j, q, &ps, &pm);
                                      CHECK(s < 64 && m < 64); CHECK(s == ps && m == pm); }
    }
    // the four block dequantizers agree with production element for element on random blocks with finite scales
    for (int it = 0; it < 20000; ++it) {
        uint8_t b[32]; for (auto& v : b) v = (uint8_t)g(); b[1] &= 0x7B;     // keep the fp16 scale finite
        float y0[64], y1[64];
        dequant_2bit_bias1(b, y0); art::dequantize_q2_0(b, y1); for (int i = 0; i < 64; ++i) CHECK(same(y0[i], y1[i]));
        dequant_nibble_bias8(b, y0); art::dequantize_q4_0(b, y1); for (int i = 0; i < 32; ++i) CHECK(same(y0[i], y1[i]));
        dequant_5bit_bias16(b, y0); art::dequantize_q5_0(b, y1); for (int i = 0; i < 32; ++i) CHECK(same(y0[i], y1[i]));
        dequant_codebook16(b, y0); art::dequantize_iq4_nl(b, y1); for (int i = 0; i < 32; ++i) CHECK(same(y0[i], y1[i]));
        CHECK(same(half_widen(le_u16(b)), art::fp16_to_fp32(art::read_u16(b))));
    }
    return forms_report("ScalarDequantizers");
}
