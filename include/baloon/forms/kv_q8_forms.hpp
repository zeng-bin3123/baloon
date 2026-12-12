// kv_q8_forms.hpp - the KvQ8Quant theory module (src/kernels/cuda/kv_q8.cu) as code: an INT8 KV cache with one fp16 scale per
// 64-value group. Form identifiers: clamp127 (the `q < -127 ? -127 : q > 127 ? 127 : q` clamp), scaleIdx -> kv_scale_index.
// Append quantizes against the stored scale: scale = fp16(amax / 127), code = clamp127(round(x / scale)), scale 0 gives code 0.
// Gather dequantizes four consecutive values per thread; 64 is a multiple of 4, so the four share one group.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "baloon/forms/f16_bits_forms.hpp"
#include "baloon/forms/scalar_dequant_forms.hpp"

namespace baloon {
namespace forms {

constexpr int kKvGroup = 64;                 // values per fp16 scale
constexpr int kKvRealHeadDim = 256;          // real_groups: 256 / 64 = 4
constexpr int kKvRealGroups = kKvRealHeadDim / kKvGroup;
constexpr int kKvBlockThreads = 64;          // block_two_warps: 64 threads = 2 warps of 32
constexpr int kKvGatherPerThread = 4;

BALOON_FORMS_HD inline int clamp127(int q) { return q < -127 ? -127 : (q > 127 ? 127 : q); }
BALOON_FORMS_HD inline uint32_t kv_scale_index(uint32_t row, uint32_t groups, uint32_t g) { return row * groups + g; }
BALOON_FORMS_HD inline uint32_t kv_group_of(uint32_t d) { return d / (uint32_t)kKvGroup; }

// scale = fp16(amax / 127)
BALOON_FORMS_HD inline uint16_t kv_group_scale(const float* x) {
    float amax = 0.f;
    for (int i = 0; i < kKvGroup; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float s = amax / 127.f; uint32_t u; memcpy(&u, &s, 4);
    return fp16_encode_rne(u);
}
// code = clamp127(round(x / stored scale)); a zero stored scale gives code 0
BALOON_FORMS_HD inline int8_t kv_code(float x, uint16_t stored_scale) {
    const float s = half_widen(stored_scale);
    if (s == 0.f) return 0;
    return (int8_t)clamp127((int)rintf(x / s));
}
// append one row: head_dim values -> codes, plus one scale per group at kv_scale_index(row, groups, g)
BALOON_FORMS_HD inline void kv_append_row(const float* x, int head_dim, uint32_t row, int8_t* codes, uint16_t* scales) {
    const uint32_t groups = (uint32_t)(head_dim / kKvGroup);
    for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t sc = kv_group_scale(x + g * kKvGroup);
        scales[kv_scale_index(row, groups, g)] = sc;
        for (int i = 0; i < kKvGroup; ++i) codes[(size_t)row * head_dim + g * kKvGroup + i] = kv_code(x[g * kKvGroup + i], sc);
    }
}
// gather: the quad of 4 consecutive values at quad*4 reads the one scale of their shared group
BALOON_FORMS_HD inline void kv_gather_quad(const int8_t* codes, const uint16_t* scales, int head_dim, uint32_t row, uint32_t quad,
                                           float* out4) {
    const uint32_t groups = (uint32_t)(head_dim / kKvGroup);
    const float sc = half_widen(scales[kv_scale_index(row, groups, kv_group_of(quad * kKvGatherPerThread))]);
    for (int j = 0; j < kKvGatherPerThread; ++j) out4[j] = sc * (float)codes[(size_t)row * head_dim + quad * 4 + j];
}

}  // namespace forms
}  // namespace baloon
