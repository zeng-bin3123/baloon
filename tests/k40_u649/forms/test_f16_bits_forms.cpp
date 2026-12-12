// test_f16_bits_forms.cpp - every statement of the F16Bits theory module, checked against include/baloon/forms/f16_bits_forms.hpp
// and cross-checked against the production converters in include/baloon/f16_bits.hpp.
#include <cstring>
#include <random>
#include "baloon/f16_bits.hpp"
#include "baloon/forms/f16_bits_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;
namespace fb = baloon::f16bits;

int main() {
    // normShift_snd_le: the shift count is at most s + fuel, for every fuel, mantissa and start.
    for (uint32_t f = 0; f <= 12; ++f)
        for (uint32_t m = 0; m < 0x800u; ++m) CHECK(subnormal_normalize(f, m, 3).shift <= 3 + f);
    // decode_subnormal_exponent_range: with fuel 10 the exponent field 113 - s lies in 103..113.
    for (uint32_t m = 0; m < 0x400u; ++m) { uint32_t e = 113u - subnormal_normalize(10, m).shift; CHECK(e >= 103 && e <= 113); }
    // the encode / decode regression vectors (enc_* and dec_* theorems).
    for (const auto& v : fp16_oracle_vectors::encode) { CHECK_EQ(fp16_encode_rne(v.f32), v.f16); }
    for (const auto& v : fp16_oracle_vectors::decode) { CHECK_EQ(fp16_decode_exact(v.f16), v.f32); }
    // roundtrip_* theorems.
    for (uint16_t h : fp16_oracle_vectors::roundtrip) CHECK_EQ(fp16_encode_rne(fp16_decode_exact(h)), h);
    // decode never rounds: every non-NaN half round-trips exactly, and agrees bit for bit with the production decoder.
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const uint32_t d = fp16_decode_exact((uint16_t)h);
        float pf = fb::f32_from_f16((uint16_t)h); uint32_t pb; std::memcpy(&pb, &pf, 4);
        const bool nan = ((h >> 10) & 0x1F) == 31 && (h & 0x3FF);
        if (!nan) { CHECK_EQ(fp16_encode_rne(d), (uint16_t)h); CHECK_EQ(d, pb); }
    }
    // the production encoder implements the same function on finite and infinite inputs.
    std::mt19937 g(649);
    for (int i = 0; i < 2000000; ++i) {
        uint32_t x = g(); if (((x >> 23) & 0xFF) == 0xFF && (x & 0x7FFFFF)) continue;
        float f; std::memcpy(&f, &x, 4); CHECK_EQ(fb::f16_from_f32(f), fp16_encode_rne(x));
    }
    return forms_report("F16Bits");
}
