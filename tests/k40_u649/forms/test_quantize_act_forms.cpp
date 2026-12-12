// test_quantize_act_forms.cpp - every statement of the ActivationQuantizeBlocks theory module on quantize_act_forms.hpp.
#include <cmath>
#include <random>
#include <vector>
#include "baloon/forms/quantize_act_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;

int main() {
    CHECK(kQ80Bytes == 34 && kQ8KBytes == 292 && kQ8KBsumsOffset == 260);                 // layouts
    for (int n = 0; n < 4096; n += 32) CHECK(n / 32 * 32 == n);                             // q80_blocks_cover
    for (int n = 0; n < 65536; n += 256) CHECK(n / 256 * 256 == n);                         // q8K_blocks_cover
    for (int j = 0; j < 16; ++j) for (int ii = 0; ii < 16; ++ii) CHECK(j * 16 + ii < 256);  // bsum_index_lt
    for (int v = -1000; v <= 1000; ++v) {                                                     // clamp theorems
        CHECK(clamp_scaled(v) >= -127 && clamp_scaled(v) <= 127); CHECK(clamp_ref(v) >= -128 && clamp_ref(v) <= 127);
        if (v >= -127) CHECK(clamp_scaled(v) == clamp_ref(v));
        CHECK(clamp_k(v) <= 127); if (v >= -127 && v <= 127) CHECK(clamp_k(v) == v);
    }
    for (uint64_t i = 0; i < (1ull << 32); i += 65521) { int m = magic_low((uint32_t)i); CHECK(m >= -4194304 && m <= 4194303); }
    std::mt19937 g(6491); std::uniform_real_distribution<float> ud(-4000000.f, 4000000.f);
    for (int i = 0; i < 1000000; ++i) { float x = ud(g); CHECK(magic_round(x) == (int)std::nearbyint(x)); }  // round-to-nearest-even
    for (int q = -128; q <= 127; ++q) CHECK(to_i8(to_u8(q)) == q);                         // int8_roundtrip
    for (uint32_t v = 0; v < 65536; ++v) { uint8_t p[2]; put_u16(p, (uint16_t)v); CHECK(le_u16(p) == v); }  // scale_bytes_*
    for (int64_t nb = 0; nb < 5000; ++nb) { CHECK(nb <= quant_grid(nb, kQ80Threads) * 128); CHECK(nb <= quant_grid(nb, kQ8KThreads) * 64); }
    // quantizer behaviour on random and zero blocks
    std::normal_distribution<float> nd(0.f, 2.f);
    for (int it = 0; it < 3000; ++it) {
        std::vector<float> x(kQK_K); for (auto& v : x) v = nd(g);
        if (it % 50 == 0) for (auto& v : x) v = 0.f;
        uint8_t b0[kQ80Bytes], b1[kQ80Bytes], bk[kQ8KBytes];
        quant_q80(x.data(), b0); quant_q80_scaled(x.data(), 1.f, b1); quant_q8k(x.data(), bk);
        float amax = 0.f; for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[j]));
        const float s = amax / 127.f; uint32_t u; std::memcpy(&u, &s, 4);
        CHECK(le_u16(b0) == fp16_encode_rne(u) && le_u16(b1) == fp16_encode_rne(u));       // scale = fp16(amax/127)
        for (int j = 0; j < 32; ++j) {
            CHECK(to_i8(b1[2 + j]) >= -127);                                                  // scaled clamp
            const float sd = half_widen(le_u16(b0));
            CHECK(std::fabs(dequant_q80(b0, j) - x[j]) <= sd * 0.5f + sd * 127.f / 1024.f + 1e-6f);
        }
        float d; std::memcpy(&d, bk, 4); const int16_t* bs = (const int16_t*)(bk + kQ8KBsumsOffset);
        for (int k = 0; k < 16; ++k) {                                                        // bsums == sum, fits int16
            int sum = 0; for (int l = 0; l < 16; ++l) { int q = to_i8(bk[4 + k * 16 + l]); CHECK(q >= -127 && q <= 127); sum += q; }
            CHECK(bs[k] == sum && sum >= -2032 && sum <= 2032);
        }
        if (it % 50 == 0) { CHECK(d == 0.f); for (int i = 4; i < kQ8KBytes; ++i) CHECK(bk[i] == 0); }   // zero block
        else for (int j = 0; j < kQK_K; ++j) CHECK(std::fabs(dequant_q8k(bk, j) - x[j]) <= std::fabs(d) * 0.5001f);
    }
    return forms_report("ActivationQuantizeBlocks");
}
