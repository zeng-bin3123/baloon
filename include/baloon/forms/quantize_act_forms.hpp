// quantize_act_forms.hpp - the ActivationQuantizeBlocks theory module (src/kernels/cuda/quantize_act.cu) as code. Form
// identifiers: quantize_q8_0 -> quant_q80, quantize_q8_0_scaled -> quant_q80_scaled, quantize_q8_K -> quant_q8k,
// nearest_int_dev -> magic_round, dequant_q8_0 -> dequant_q80, dequant_q8_K -> dequant_q8k.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "baloon/forms/f16_bits_forms.hpp"
#include "baloon/forms/scalar_dequant_forms.hpp"

namespace baloon {
namespace forms {

// § block layouts: block_q8_0 = fp16 d + 32 int8 (34 B); block_q8_K = f32 d + 256 int8 + 16 int16 bsums (292 B)
constexpr int kQK8_0 = 32, kQ80Bytes = 2 + 32;
constexpr int kQK_K = 256, kQ8KBytes = 4 + 256 + 2 * 16, kQ8KBsumsOffset = 4 + 256, kQ8KBsums = 16;
constexpr int kQ80Threads = 128, kQ8KThreads = 64;
BALOON_FORMS_HD inline int64_t quant_grid(int64_t nb, int threads) { return (nb + threads - 1) / threads; }

// § clamps: ggml reference [-128,127]; CPU-matching scaled [-127,127]; Q8_K min(127) only
BALOON_FORMS_HD inline int clamp_ref(int v) { return v > 127 ? 127 : (v < -128 ? -128 : v); }
BALOON_FORMS_HD inline int clamp_scaled(int v) { return v < -127 ? -127 : (v > 127 ? 127 : v); }
BALOON_FORMS_HD inline int clamp_k(int v) { return v < 127 ? v : 127; }

// § magic-number rounding: keep the low 23 bits of (x + 1.5*2^23) and subtract 2^22
BALOON_FORMS_HD inline int magic_low(uint32_t i) { return (int)(i & 0x007FFFFFu) - 0x00400000; }
BALOON_FORMS_HD inline int magic_round(float x) {
    volatile float v = x + 12582912.f; const float w = v; uint32_t i; memcpy(&i, &w, 4); return magic_low(i);
}

// § int8 <-> byte
BALOON_FORMS_HD inline uint8_t to_u8(int q) { return (uint8_t)(((q % 256) + 256) % 256); }
BALOON_FORMS_HD inline int to_i8(uint32_t u) { return u < 128 ? (int)u : (int)u - 256; }
BALOON_FORMS_HD inline void put_u16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v % 256); p[1] = (uint8_t)(v / 256); }

// quant_q80: ggml reference; d = amax/127, id = d ? 1/d : 0, q = clamp_ref(roundf(x*id)), stored d = fp16(d)
BALOON_FORMS_HD inline void quant_q80(const float* x, uint8_t* ob) {
    float amax = 0.f; for (int j = 0; j < kQK8_0; ++j) amax = fmaxf(amax, fabsf(x[j]));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f; uint32_t u; memcpy(&u, &d, 4);
    put_u16(ob, fp16_encode_rne(u));
    for (int j = 0; j < kQK8_0; ++j) ob[2 + j] = to_u8(clamp_ref((int)roundf(x[j] * id)));
}
// quant_q80_scaled: CPU-matching; inputs pre-multiplied by `scale`, q = clamp_scaled(magic_round(v/d)), d == 0 -> 0
BALOON_FORMS_HD inline void quant_q80_scaled(const float* x, float scale, uint8_t* ob) {
    float amax = 0.f; for (int j = 0; j < kQK8_0; ++j) amax = fmaxf(amax, fabsf(x[j] * scale));
    const float d = amax / 127.f; uint32_t u; memcpy(&u, &d, 4);
    put_u16(ob, fp16_encode_rne(u));
    for (int j = 0; j < kQK8_0; ++j) { const float v = x[j] * scale; ob[2 + j] = to_u8(clamp_scaled(d != 0.f ? magic_round(v / d) : 0)); }
}
// quant_q8k: iscale = -127/max (signed max by |x|), q = clamp_k(magic_round(iscale*x)), bsums of 16, d = 1/iscale;
// a zero block writes d = 0 and zeroed quants and bsums
BALOON_FORMS_HD inline void quant_q8k(const float* x, uint8_t* ob) {
    float amax = 0.f, mx = 0.f;
    for (int j = 0; j < kQK_K; ++j) { const float a = fabsf(x[j]); if (a > amax) { amax = a; mx = x[j]; } }
    float d = 0.f; int8_t q[kQK_K]; int16_t bs[kQ8KBsums];
    if (amax == 0.f) { for (auto& v : q) v = 0; for (auto& v : bs) v = 0; }
    else {
        const float iscale = -127.f / mx;
        for (int j = 0; j < kQK_K; ++j) q[j] = (int8_t)clamp_k(magic_round(iscale * x[j]));
        for (int k = 0; k < kQ8KBsums; ++k) { int s = 0; for (int l = 0; l < 16; ++l) s += q[k * 16 + l]; bs[k] = (int16_t)s; }
        d = 1.f / iscale;
    }
    memcpy(ob, &d, 4); memcpy(ob + 4, q, kQK_K); memcpy(ob + kQ8KBsumsOffset, bs, 2 * kQ8KBsums);
}
BALOON_FORMS_HD inline float dequant_q80(const uint8_t* blocks, int64_t i) {
    const uint8_t* b = blocks + (i / kQK8_0) * kQ80Bytes;
    return half_widen(le_u16(b)) * (float)to_i8(b[2 + i % kQK8_0]);
}
BALOON_FORMS_HD inline float dequant_q8k(const uint8_t* blocks, int64_t i) {
    const uint8_t* b = blocks + (i / kQK_K) * kQ8KBytes; float d; memcpy(&d, b, 4);
    return d * (float)to_i8(b[4 + i % kQK_K]);
}

}  // namespace forms
}  // namespace baloon
