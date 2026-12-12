// test_kv_q8_forms.cpp - every statement of the KvQ8Quant theory module on kv_q8_forms.hpp.
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include "baloon/forms/kv_q8_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;

int main() {
    // clamp127_bounds / clamp127_id / clamp127_idem
    for (int q = -100000; q <= 100000; ++q) {
        const int c = clamp127(q);
        CHECK(c >= -127 && c <= 127);
        if (q >= -127 && q <= 127) CHECK(c == q);
        CHECK(clamp127(c) == c);
    }
    CHECK(clamp127(-128) == -127);                                    // -128 is never produced
    // scaleIdx_lt
    for (uint32_t row = 0; row < 64; ++row)
        for (uint32_t groups = 1; groups <= 8; ++groups)
            for (uint32_t g = 0; g < groups; ++g) {
                CHECK(kv_scale_index(row, groups, g) == row * groups + g);
                CHECK(kv_scale_index(row, groups, g) < (row + 1) * groups);
            }
    // real_groups, group_lt, block_two_warps
    CHECK(kKvRealGroups == 4 && 256 / 64 == 4);
    for (uint32_t d = 0; d < 256; ++d) CHECK(kv_group_of(d) < 4);
    CHECK(kKvBlockThreads / 32 == 2);
    // gather_group_uniform
    for (uint32_t q4 = 0; q4 < 4096; ++q4)
        for (uint32_t j = 0; j < 4; ++j) CHECK(kv_group_of(q4 * 4 + j) == kv_group_of(q4 * 4));

    // source semantics: scale = fp16(amax/127), code = clamp127(round(x/scale)), scale 0 -> code 0, gather reconstructs
    std::mt19937 g(649); std::normal_distribution<float> nd(0.f, 3.f);
    const int hd = kKvRealHeadDim, rows = 8;
    for (int it = 0; it < 500; ++it) {
        std::vector<float> x((size_t)rows * hd);
        for (auto& v : x) v = nd(g);
        if (it % 25 == 0) for (int i = 0; i < kKvGroup; ++i) x[i] = 0.f;   // one all-zero group
        std::vector<int8_t> codes((size_t)rows * hd); std::vector<uint16_t> scales((size_t)rows * kKvRealGroups);
        for (int r = 0; r < rows; ++r) kv_append_row(x.data() + (size_t)r * hd, hd, (uint32_t)r, codes.data(), scales.data());
        for (int r = 0; r < rows; ++r)
            for (int gi = 0; gi < kKvRealGroups; ++gi) {
                const float* xg = x.data() + (size_t)r * hd + gi * kKvGroup;
                float amax = 0.f; for (int i = 0; i < kKvGroup; ++i) amax = std::fmax(amax, std::fabs(xg[i]));
                const float s = amax / 127.f; uint32_t u; std::memcpy(&u, &s, 4);
                const uint16_t sc = scales[kv_scale_index((uint32_t)r, kKvRealGroups, (uint32_t)gi)];
                CHECK_EQ(sc, fp16_encode_rne(u));
                const float sd = half_widen(sc);
                for (int i = 0; i < kKvGroup; ++i) {
                    const int8_t c = codes[(size_t)r * hd + gi * kKvGroup + i];
                    CHECK(c >= -127 && c <= 127);
                    if (sd == 0.f) CHECK(c == 0);
                    else CHECK(c == clamp127((int)std::rint(xg[i] / sd)));
                }
            }
        for (int r = 0; r < rows; ++r)
            for (uint32_t quad = 0; quad < (uint32_t)(hd / 4); ++quad) {
                float o[4]; kv_gather_quad(codes.data(), scales.data(), hd, (uint32_t)r, quad, o);
                const float sd = half_widen(scales[kv_scale_index((uint32_t)r, kKvRealGroups, kv_group_of(quad * 4))]);
                for (int j = 0; j < 4; ++j) {
                    const float xv = x[(size_t)r * hd + quad * 4 + j];
                    CHECK(o[j] == sd * (float)codes[(size_t)r * hd + quad * 4 + j]);
                    CHECK(std::fabs(o[j] - xv) <= sd * 0.5f + std::fabs(xv) * 1e-3f + 1e-6f);
                }
            }
    }
    return forms_report("KvQ8Quant");
}
