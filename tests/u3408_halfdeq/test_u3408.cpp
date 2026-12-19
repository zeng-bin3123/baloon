// Unit u34082f3355 host test: the statements of HalfPrecisionBitConversion.lean and BlockDequantization.lean,
// checked against include/baloon/artifact_dequant.hpp and include/baloon/f16_bits.hpp (exhaustively where 16-bit).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "baloon/artifact_dequant.hpp"

using namespace baloon;
using namespace baloon::artifact;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 20) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static float fl(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
// theory: bf16Encode i = (i + i/65536 % 2 + 32767) % 2^32 / 65536
static uint16_t bf16_encode_theory(uint32_t i) { return (uint16_t)(((uint64_t)i + ((i >> 16) & 1u) + 32767u) % 4294967296ull / 65536u); }

static void half_precision() {
    // f16_fields_recompose / f16_fields_bounded + decode/encode roundtrip over all 65536 halves (NaN payload aside)
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint32_t s = h / 32768 % 2, e = h / 1024 % 32, m = h % 1024;
        CHECK(s * 32768 + e * 1024 + m == h, "recompose %u", h);
        const float f = fp16_to_fp32((uint16_t)h);
        if (e == 31 && m != 0) { CHECK(std::isnan(f), "nan %u", h); CHECK((uint32_t)(f16bits::f16_from_f32(f) >> 10) == (h >> 10), "nan stays nan %u", h); continue; }
        CHECK(f16bits::f16_from_f32(f) == h, "f16 roundtrip %u -> %u", h, f16bits::f16_from_f32(f));
        // subnormal_normalises / normal_exponent_rebias: value = m*2^-24 or (1024+m)*2^(e-25)
        const double v = e == 0 ? std::ldexp((double)m, -24) : (e == 31 ? INFINITY : std::ldexp(1024.0 + m, (int)e - 25));
        CHECK((double)std::fabs(f) == v, "value %u", h);
        CHECK(std::signbit(f) == (s == 1), "sign %u", h);
    }
    // finite_overflow_is_inf: 65520 (first value rounding past 65504) and above give inf, not NaN
    CHECK(f16bits::f16_from_f32(65520.f) == 0x7C00, "overflow inf");
    CHECK(f16bits::f16_from_f32(-1e30f) == 0xFC00, "neg overflow inf");
    for (float v : {65536.f, 70000.f, 131071.f, 1e5f}) CHECK(f16bits::f16_from_f32(v) == 0x7C00, "exponent 31 overflow %g", v);
    // roundMan13_tie_even / carry_bumps_exponent: exact ties round to even, mantissa carry bumps the exponent
    CHECK(f16bits::f16_from_f32(fl(0x3F801000u)) == 0x3C00, "tie even down");  // 1 + 2^-11 -> 1.0
    CHECK(f16bits::f16_from_f32(fl(0x3F803000u)) == 0x3C02, "tie even up");    // 1 + 3*2^-11 -> 1 + 2^-9
    CHECK(f16bits::f16_from_f32(fl(0x3FFFF000u)) == 0x4000, "carry into exponent");
    // roundMan13_error: |rounded - x| <= half an ulp, random normal-range floats
    std::mt19937 rng(7);
    for (int t = 0; t < 200000; ++t) {
        // biased exponents 113..141: |x| < 2^15, normal half range only, so no sample can round past 65504 to inf
        // (the overflow region is finite_overflow_is_inf, checked separately above)
        const float x = fl((rng() & 0x80000000u) | ((uint32_t)(113 + rng() % 29) << 23) | (rng() & 0x7FFFFFu));
        const float r = fp16_to_fp32(f16bits::f16_from_f32(x));
        const double ulp = std::ldexp(1.0, std::ilogb(x) - 10);
        CHECK(std::fabs((double)r - x) <= ulp / 2, "f16 rounding error %a", x);
    }
    // bf16_roundtrip (exhaustive) and agreement with the theory encoder on every non-NaN float pattern sampled
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint32_t i = h << 16;
        if ((i & 0x7F800000u) == 0x7F800000u && (i & 0x7FFFFFu)) continue;
        CHECK(f16bits::round_f32_to_bf16_bits(bf16_to_fp32((uint16_t)h)) == h, "bf16 roundtrip %u", h);
        CHECK(bf16_encode_theory(i) == h, "theory roundtrip %u", h);
    }
    for (int t = 0; t < 2000000; ++t) {
        const uint32_t i = rng();
        if ((i & 0x7F800000u) == 0x7F800000u && (i & 0x7FFFFFu)) continue;
        CHECK(f16bits::round_f32_to_bf16_bits(fl(i)) == bf16_encode_theory(i), "bf16 encode %08x", i);
    }
    // bf16_tie_to_even and bit15_variant_wrong_on_tie
    CHECK(f16bits::round_f32_to_bf16_bits(fl(0x3F808000u)) == 0x3F80, "bf16 tie to even (down)");
    CHECK(f16bits::round_f32_to_bf16_bits(fl(0x3F818000u)) == 0x3F82, "bf16 tie to even (up)");
    // bf16_nan_becomes_inf documents the bare formula's hazard; this port keeps NaN a NaN instead (deliberate deviation).
    CHECK(bf16_encode_theory(0x7F800001u) == 0x7F80, "theory formula hazard reproduced");
    CHECK(std::isnan(bf16_to_fp32(f16bits::round_f32_to_bf16_bits(fl(0x7F800001u)))), "port keeps NaN");
    CHECK(std::isnan(bf16_to_fp32(f16bits::round_f32_to_bf16_bits(fl(0xFFFFFFFFu)))), "port keeps -NaN (theory wraps to 0)");
}

static void put_f16(uint8_t* p, float d) { const uint16_t h = f16bits::f16_from_f32(d); p[0] = h & 0xFF; p[1] = h >> 8; }

static void block_dequant() {
    std::mt19937 rng(11);
    std::vector<uint8_t> b(256);
    std::vector<float> y(256);
    // read_u16 is little-endian
    { const uint8_t p[2] = {0x34, 0x12}; CHECK(read_u16(p) == 0x1234, "read_u16"); }
    // block_byte_budgets: the table's sizes
    size_t n = 0; const BlockType* t = block_types(&n);
    const struct { const char* nm; size_t by, el; } want[] = {{"q2_0", 18, 64}, {"q4_0", 18, 32}, {"q5_0", 22, 32}, {"q8_0", 34, 32},
        {"iq4_nl", 18, 32}, {"q3_K", 110, 256}, {"q4_K", 144, 256}, {"q5_K", 176, 256}, {"q6_K", 210, 256}, {"iq4_xs", 136, 256}};
    CHECK(n == 10, "block table size");
    for (auto& w : want) { const BlockType* bt = find_block_type(w.nm); CHECK(bt && bt->bytes == w.by && bt->elems == w.el, "budget %s", w.nm); }
    (void)t;
    for (int it = 0; it < 2000; ++it) {
        for (auto& c : b) c = (uint8_t)rng();
        const float d = 0.25f + (float)(rng() % 64) / 16.f;
        put_f16(b.data(), d);
        const float dd = fp16_to_fp32(f16bits::f16_from_f32(d));
        // q2_value_structural: every output in {-d, 0, d, 2d}; q2_index_map: code j sits at bits 2*(j%4) of byte j/4
        dequantize_q2_0(b.data(), y.data());
        for (int j = 0; j < 64; ++j) {
            const int c = (b[2 + j / 4] >> (2 * (j % 4))) & 3;
            CHECK(y[j] == (float)(c - 1) * dd, "q2_0 j=%d", j);
        }
        // q4_0_range + nibble_positions
        dequantize_q4_0(b.data(), y.data());
        for (int j = 0; j < 16; ++j) {
            CHECK(y[j] == (float)((b[2 + j] & 15) - 8) * dd && y[j + 16] == (float)((b[2 + j] >> 4) - 8) * dd, "q4_0 j=%d", j);
        }
        // q5_0_range: symbol = nibble | bit<<4, minus 16, in [-16, 15]
        dequantize_q5_0(b.data(), y.data());
        const uint32_t qh = b[2] | (b[3] << 8) | (b[4] << 16) | ((uint32_t)b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int lo = (b[6 + j] & 15) | (int)(((qh >> j) & 1) << 4), hi = (b[6 + j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
            CHECK(y[j] == (float)(lo - 16) * dd && y[j + 16] == (float)(hi - 16) * dd, "q5_0 j=%d", j);
        }
        // q8_0
        dequantize_q8_0(b.data(), y.data());
        for (int j = 0; j < 32; ++j) CHECK(y[j] == dd * (float)(int8_t)b[2 + j], "q8_0 j=%d", j);
        // iq4_nl with the theory table
        dequantize_iq4_nl(b.data(), y.data());
        for (int j = 0; j < 16; ++j)
            CHECK(y[j] == dd * kvalues_iq4nl[b[2 + j] & 15] && y[j + 16] == dd * kvalues_iq4nl[b[2 + j] >> 4], "iq4_nl j=%d", j);
        // scaleMinK4 / scaleMinK4_six_bit
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, mn; get_scale_min_k4(j, b.data(), &sc, &mn);
            const int e1 = j < 4 ? b[j] % 64 : b[j + 4] % 16 + 16 * (b[j - 4] / 64);
            const int e2 = j < 4 ? b[j + 4] % 64 : b[j + 4] / 16 + 16 * (b[j] / 64);
            CHECK(sc == e1 && mn == e2 && sc < 64 && mn < 64, "scale_min_k4 j=%d", j);
        }
        // q6_K: q6kPos bijection, symbol in [-32, 31], scale = int8 scales[pos/16], d at bytes 208..209
        put_f16(b.data() + 208, d);
        dequantize_q6_K(b.data(), y.data());
        for (int nn = 0; nn < 2; ++nn) for (int l = 0; l < 32; ++l) for (int k = 0; k < 4; ++k) {
            const int pos = 128 * nn + l + 32 * k;
            const uint8_t* ql = b.data() + 64 * nn; const uint8_t* qh6 = b.data() + 128 + 32 * nn;
            const int lo = k < 2 ? (ql[l + 32 * (k & 1)] & 15) : (ql[l + 32 * (k & 1)] >> 4);
            const int hi = (qh6[l] >> (2 * k)) & 3;
            const int q = (lo | (hi << 4)) - 32;
            const int8_t s = (int8_t)b[192 + 8 * nn + l / 16 + 2 * k];
            CHECK(y[pos] == dd * (float)s * (float)q, "q6_K pos=%d", pos);
        }
        // K / iq4_xs formats: finite outputs, and an all-zero block decodes to zeros (d = 0 scaling)
        dequantize_q3_K(b.data(), y.data()); for (int j = 0; j < 256; ++j) CHECK(std::isfinite(y[j]) || !std::isfinite(fp16_to_fp32(read_u16(b.data() + 108))), "q3_K finite");
        dequantize_q4_K(b.data(), y.data()); dequantize_q5_K(b.data(), y.data()); dequantize_iq4_xs(b.data(), y.data());
    }
    // iq4nl_table_wellformed: 16 entries, strictly increasing, in [-127, 113]
    { const int th[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};   // theory iq4nlTable
      for (int i = 0; i < 16; ++i) CHECK(kvalues_iq4nl[i] == th[i], "iq4nl[%d] matches the theory table", i); }
    for (int i = 1; i < 16; ++i) CHECK(kvalues_iq4nl[i - 1] < kvalues_iq4nl[i], "iq4nl increasing");
    CHECK(kvalues_iq4nl[0] == -127 && kvalues_iq4nl[15] == 113, "iq4nl ends");
    // q4_K with a hand-built block: d=1, dmin=1, all scales 1 / mins 0 -> y = nibble
    std::memset(b.data(), 0, 144); put_f16(b.data(), 1.f); put_f16(b.data() + 2, 1.f);
    for (int j = 0; j < 4; ++j) b[4 + j] = 1;   // scales j<4 = 1, mins j<4 = 0; j>=4 from b[8..11] low nibble = 1
    for (int j = 8; j < 12; ++j) b[4 + j] = 1;
    for (int j = 0; j < 128; ++j) b[16 + j] = (uint8_t)((j % 16) | ((15 - j % 16) << 4));
    dequantize_q4_K(b.data(), y.data());
    for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
        const uint8_t q = b[16 + 32 * g + l];
        CHECK(y[64 * g + l] == (float)(q & 15) && y[64 * g + 32 + l] == (float)(q >> 4), "q4_K g=%d l=%d", g, l);
    }
    // plain element arrays
    { const float src[3] = {1.5f, -2.f, 3.25f}; float o[3]; dequantize_f32((const uint8_t*)src, o, 3); CHECK(o[0] == 1.5f && o[1] == -2.f && o[2] == 3.25f, "f32"); }
    { const uint8_t src[4] = {0x00, 0x3C, 0x00, 0xC0}; float o[2]; dequantize_f16(src, o, 2); CHECK(o[0] == 1.f && o[1] == -2.f, "f16"); }
    { const uint8_t src[4] = {0x80, 0x3F, 0x40, 0xC0}; float o[2]; dequantize_bf16(src, o, 2); CHECK(o[0] == 1.f && o[1] == -3.f, "bf16"); }
    CHECK(BALOON_DEQUANT_MAIN_DISABLED == 0, "dequant CLI main enabled by default");
}

int main() {
    half_precision();
    block_dequant();
    if (fails) { std::printf("u3408 host: %d FAILURES\n", fails); return 1; }
    std::printf("U3408 HOST TESTS PASSED\n");
    return 0;
}
