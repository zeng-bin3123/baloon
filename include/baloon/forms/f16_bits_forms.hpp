// f16_bits_forms.hpp - the F16Bits theory module (include/ref/kernels/f16_bits.hpp) as code, under its form template
// identifiers: f16FromF32Bits -> fp16_encode_rne, f32FromF16Bits -> fp16_decode_exact, normShift -> subnormal_normalize,
// regression vectors -> fp16_oracle_vectors. Every function works on raw bit patterns, exactly as the model does.
#pragma once
#include <cstdint>
#if defined(__CUDACC__) || defined(__HIP__) || defined(__CUDA__)
#define BALOON_FORMS_HD __host__ __device__
#else
#define BALOON_FORMS_HD
#endif

namespace baloon {
namespace forms {

// f16FromF32Bits: round-to-nearest-even f32 -> fp16. inf/NaN (raw exponent 255) stays inf/NaN (quiet bit 0x200 for NaN);
// a finite value too large saturates to signed inf; e < -10 underflows to signed zero; subnormal results restore the
// implicit 1 and round at the moved point; normal results round from the 13 dropped bits and a carry may reach inf.
BALOON_FORMS_HD inline uint16_t fp16_encode_rne(uint32_t x) {
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint16_t)(sign | 0x7C00u | (man != 0 ? 0x200u : 0u));
    const int e = (int)rawexp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = man | 0x800000u;
        const uint32_t sh = (uint32_t)(14 - e);              // 14..24
        uint32_t h = (m >> sh) & 0x3FFu;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) h += 1u;
        return (uint16_t)(sign | h);
    }
    uint32_t h = sign | ((uint32_t)e << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;
    return (uint16_t)h;
}

// normShift: shift the mantissa left until bit 10 is set, with `fuel` steps at most; returns the shift count and
// writes the shifted mantissa. The count grows by at most one per step (normShift_snd_le).
struct NormShift { uint32_t mantissa; uint32_t shift; };
BALOON_FORMS_HD inline NormShift subnormal_normalize(uint32_t fuel, uint32_t m, uint32_t s = 0) {
    while (fuel > 0 && (m & 0x400u) == 0) { m <<= 1; s += 1; fuel -= 1; }
    return NormShift{m, s};
}

// f32FromF16Bits: exact fp16 -> f32; subnormals are normalised (exponent field 113 - s, never flushed to zero).
BALOON_FORMS_HD inline uint32_t fp16_decode_exact(uint16_t h16) {
    const uint32_t h = h16;
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    if (ex == 0) {
        if (man == 0) return sign;
        const NormShift r = subnormal_normalize(10, man, 0);
        return sign | ((113u - r.shift) << 23) | ((r.mantissa & 0x3FFu) << 13);
    }
    if (ex == 31) return sign | 0x7F800000u | (man << 13);
    return sign | ((ex + 112u) << 23) | (man << 13);
}

// The regression vectors of the module: every encode regime, the decode edge cases, and fp16 round trips.
struct Fp16EncodeVector { uint32_t f32; uint16_t f16; const char* what; };
struct Fp16DecodeVector { uint16_t f16; uint32_t f32; const char* what; };
struct fp16_oracle_vectors {
    static constexpr Fp16EncodeVector encode[] = {
        {0x3F800000u, 0x3C00u, "1.0 (not 0x3C01)"},     {0x7F800000u, 0x7C00u, "+inf"},
        {0xFF800000u, 0xFC00u, "-inf"},                 {0x7FC00000u, 0x7E00u, "quiet NaN"},
        {0x47800000u, 0x7C00u, "65536 saturates"},      {0x7149F2CAu, 0x7C00u, "1e30 saturates, not NaN"},
        {0x477FE000u, 0x7BFFu, "65504 exact"},          {0x477FF000u, 0x7C00u, "65520 tie carries to inf"},
        {0x33800000u, 0x0001u, "2^-24 exact"},          {0x33000000u, 0x0000u, "2^-25 tie to even"},
        {0x33400000u, 0x0001u, "1.5*2^-25 rounds up"},  {0x32800000u, 0x0000u, "2^-26 underflows"},
        {0x80000000u, 0x8000u, "-0 keeps sign"},
    };
    static constexpr Fp16DecodeVector decode[] = {
        {0x0001u, 0x33800000u, "min subnormal"}, {0x03FFu, 0x387FC000u, "max subnormal"},
        {0x0400u, 0x38800000u, "min normal"},    {0x3C00u, 0x3F800000u, "1.0"},
        {0x7C00u, 0x7F800000u, "+inf"},          {0x8000u, 0x80000000u, "-0"},
    };
    static constexpr uint16_t roundtrip[] = {0x0001u, 0x03FFu, 0x8001u, 0x3C00u, 0x7BFFu, 0x0400u};
};

}  // namespace forms
}  // namespace baloon
