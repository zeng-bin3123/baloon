// scalar_dequant_forms.hpp - the ScalarDequantizers theory module (include/ref/artifact/dequant.hpp) as code, under its form
// template identifiers: dequantize_q2_0 -> dequant_2bit_bias1, dequantize_q4_0 -> dequant_nibble_bias8,
// dequantize_q5_0 -> dequant_5bit_bias16, dequantize_iq4_nl -> dequant_codebook16, get_scale_min_k4 -> unpack_scale_min_6bit,
// fp16_to_fp32 -> half_widen, read_u16 -> le_u16. The field/packing helpers are the model's defs (fp16Sign, q2Pack, ...).
#pragma once
#include <cstdint>
#include <cstring>
#include "baloon/forms/f16_bits_forms.hpp"

namespace baloon {
namespace forms {

// § block geometry (q2_0_block_layout, q8_q4_q5_layouts, q6k/q4k/q5k/q3k/iq4xs layouts, element_sizes)
constexpr int kQ2_0Bytes = 2 + 64 / 4, kQ2_0Elems = 64;
constexpr int kQ8_0Bytes = 2 + 32, kQ4_0Bytes = 2 + 16, kQ5_0Bytes = 2 + 4 + 16, kQ32Elems = 32;
constexpr int kQ6KBytes = 128 + 64 + 16 + 2, kQ6KDOffset = 128 + 64 + 16;
constexpr int kQ4KBytes = 2 + 2 + 12 + 128, kQ4KQsOffset = 2 + 2 + 12;
constexpr int kQ5KBytes = 2 + 2 + 12 + 32 + 128, kQ5KQhOffset = 16, kQ5KQsOffset = 16 + 32;
constexpr int kQ3KBytes = 32 + 64 + 12 + 2, kQ3KScalesOffset = 32 + 64, kQ3KDOffset = 96 + 12;
constexpr int kIQ4XSBytes = 2 + 2 + 4 + 128;
constexpr int kF32ElemBytes = 4, kF16ElemBytes = 2, kBF16ElemBytes = 2;

// § fp16 / bf16 / u16 field arithmetic
BALOON_FORMS_HD inline uint32_t fp16_sign(uint32_t h) { return h / 32768u; }
BALOON_FORMS_HD inline uint32_t fp16_exp(uint32_t h) { return h / 1024u % 32u; }
BALOON_FORMS_HD inline uint32_t fp16_man(uint32_t h) { return h % 1024u; }
BALOON_FORMS_HD inline uint16_t le_u16(const uint8_t* p) { return (uint16_t)(p[0] + p[1] * 256u); }   // readU16
BALOON_FORMS_HD inline uint32_t bf16_widen_bits(uint16_t h) { return (uint32_t)h * 65536u; }         // bf16Bits
BALOON_FORMS_HD inline float bits_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
BALOON_FORMS_HD inline float half_widen(uint16_t h) { return bits_float(fp16_decode_exact(h)); }     // exact, no flush

// § Q2_0: 4 codes per byte LSB-first, symbol = code - 1 in {-1,0,1,2}
BALOON_FORMS_HD inline uint32_t q2_code(uint32_t b, uint32_t t) { return (b >> (t * 2)) & 3u; }
BALOON_FORMS_HD inline uint32_t q2_pack(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) { return c0 + 4 * c1 + 16 * c2 + 64 * c3; }
BALOON_FORMS_HD inline int q2_symbol(uint32_t code) { return (int)code - 1; }
BALOON_FORMS_HD inline void dequant_2bit_bias1(const uint8_t* b, float* y) {
    const float d = half_widen(le_u16(b));
    for (int j = 0; j < 16; ++j)
        for (uint32_t t = 0; t < 4; ++t) y[4 * j + t] = d * (float)q2_symbol(q2_code(b[2 + j], t));
}

// § Q4_0 / Q5_0: low nibble is element j, high nibble element j+16; Q5_0 adds a fifth bit from the 32-bit qh word
BALOON_FORMS_HD inline uint32_t nib_lo(uint32_t b) { return b % 16u; }
BALOON_FORMS_HD inline uint32_t nib_hi(uint32_t b) { return b / 16u; }
BALOON_FORMS_HD inline int q4_sym(uint32_t n) { return (int)n - 8; }
BALOON_FORMS_HD inline uint32_t q5_val(uint32_t nib, uint32_t bit) { return nib + 16u * bit; }
BALOON_FORMS_HD inline int q5_sym(uint32_t n) { return (int)n - 16; }
BALOON_FORMS_HD inline void dequant_nibble_bias8(const uint8_t* b, float* y) {
    const float d = half_widen(le_u16(b));
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)q4_sym(nib_lo(b[2 + j]));
        y[j + 16] = d * (float)q4_sym(nib_hi(b[2 + j]));
    }
}
BALOON_FORMS_HD inline void dequant_5bit_bias16(const uint8_t* b, float* y) {
    const float d = half_widen(le_u16(b));
    const uint32_t qh = b[2] + b[3] * 256u + b[4] * 65536u + b[5] * 16777216u;   // qh_assemble_lt
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)q5_sym(q5_val(nib_lo(b[6 + j]), (qh >> j) & 1u));
        y[j + 16] = d * (float)q5_sym(q5_val(nib_hi(b[6 + j]), (qh >> (j + 16)) & 1u));
    }
}

// § IQ4_NL codebook: 16 strictly increasing int8-range entries, both nibbles index it
constexpr int8_t kCodebook16[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
BALOON_FORMS_HD inline void dequant_codebook16(const uint8_t* b, float* y) {
    const float d = half_widen(le_u16(b));
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)kCodebook16[nib_lo(b[2 + j])];
        y[j + 16] = d * (float)kCodebook16[nib_hi(b[2 + j])];
    }
}

// § K-type scale/min unpacking (scaleK4 / minK4): 6-bit values from the 12 packed bytes
BALOON_FORMS_HD inline void unpack_scale_min_6bit(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) { *sc = (uint8_t)(q[j] % 64u); *mn = (uint8_t)(q[j + 4] % 64u); }
    else {
        *sc = (uint8_t)(q[j + 4] % 16u + (q[j - 4] / 64u) * 16u);
        *mn = (uint8_t)(q[j + 4] / 16u + (q[j] / 64u) * 16u);
    }
}
BALOON_FORMS_HD inline int q6k_symbol(uint32_t nib, uint32_t hi) { return (int)(nib + 16u * hi) - 32; }
BALOON_FORMS_HD inline int q3k_scale(uint32_t lo, uint32_t hi) { return (int)(lo + hi * 16u) - 32; }
BALOON_FORMS_HD inline uint32_t iq4xs_ls(uint32_t sl, uint32_t sh, uint32_t ib) {
    return (ib % 2 == 0 ? sl % 16u : sl / 16u % 16u) + ((sh >> (2 * ib)) % 4u) * 16u;
}

}  // namespace forms
}  // namespace baloon
