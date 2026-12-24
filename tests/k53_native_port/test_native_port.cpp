// Unit p29442642b2: native CPU expert surface (NativeKind, act/h capacities, native_{fmt,quant_act,quant_h,gu_rows,down_rows,
// experts_available}) and the i-quant row entry points (iq512_supported, iq512_rows, iq512_gu_rows).
// Invariants: format<->type bijection, activation-buffer sizing, capacity bounds, Q8_K quantizer bounds, argument
//     validation (nothing written on a rejected call), availability gating, and an i-quant row kernel equal to the scalar model.
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "baloon/cpu_native_expert.hpp"
using namespace baloon;
static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static uint32_t rng = 20260101u;
static uint32_t rnd32() { rng = rng * 1664525u + 1013904223u; return rng; }
static float rndf() { return (float)((rnd32() >> 8) & 0xFFFF) / 32768.f - 1.f; }


// ---- two-type expert formats (gate/up type != down type), the vec_dot fallback and the gate/up kernel choice ----
// Called once the codebooks are registered.
static float q2_model(const uint8_t* row, uint32_t n, const int8_t* q, const float* d, const int32_t* hx) {   // independent Q2_0 dot
    float acc = 0.f;
    for (uint32_t b = 0; b < n / 64; ++b) {
        const uint8_t* blk = row + 18 * b; uint16_t dh; std::memcpy(&dh, blk, 2);
        float s = 0.f;
        for (uint32_t c = 0; c < 2; ++c) {
            int v = 0; for (uint32_t i = 32 * c; i < 32 * c + 32; ++i) v += ((blk[2 + i / 4] >> (2 * (i % 4))) & 3) * q[64 * b + i];
            s += d[2 * b + c] * (float)(v - hx[2 * b + c]);
        }
        acc += f16::half_to_float(dh) * s;
    }
    return acc;
}
static void two_type_checks(bool avx512) {
    const int iq[] = {16, 17, 18, 21, 22};
    const uint32_t bb[] = {66, 74, 98, 110, 82};
    // layout derived from BOTH types: the model shape 2560/640 with i-quant gate/up and Q2_0 down
    for (int k = 0; k < 5; ++k) {
        NativeFmt f; std::string err = "x";
        CHECK(native_fmt(iq[k], 42, 2560, 640, &f, &err) && f.ok && err.empty());
        CHECK(f.gu_type == iq[k] && f.d_type == 42 && f.gu_vec == NativeVecType::Q8K && f.d_vec == NativeVecType::Q8_1x32);
        CHECK(f.gu_row == 10ull * bb[k] && f.d_row == 180 && f.up_off == 640ull * f.gu_row && f.down_off == 2 * f.up_off);
        CHECK(f.bytes == 2ull * 640 * f.gu_row + 2560ull * 180 && f.act_bytes == 10 * 292 && f.h_bytes == 800);
        CHECK(f.act_bytes <= kNativeActBytes && f.h_bytes <= kNativeHBytes);
        CHECK(native_experts_available(iq[k], 42, 2560, 640));            // usable at the model shape
        CHECK(!native_experts_available(iq[k], 2560, 640));               // one type for both: 640 is not whole 256-blocks
    }
    { NativeFmt f; CHECK(native_fmt(42, 16, 2560, 768, &f) && f.gu_row == 720 && f.d_row == 3 * 66 && f.h_bytes == 3 * 292); }
    // refusals name the offending type and leave the output reset
    { NativeFmt f; f.ok = true; std::string err;
      CHECK(!native_fmt(9, 42, 2560, 640, &f, &err) && !f.ok && f.bytes == 0 && err.find(" 9 ") != std::string::npos);
      CHECK(!native_fmt(16, 9, 2560, 640, &f, &err) && err.find(" 9 ") != std::string::npos);
      CHECK(!native_fmt(7, 9, 2560, 640, &f, &err) && err.find(" 7 ") != std::string::npos);   // gu named first
      CHECK(!native_fmt(16, 42, 2560 + 64, 640, &f, &err) && !err.empty());                    // n_embd not whole 256-blocks
      CHECK(!native_fmt(16, 42, 2560, 650, &f, &err));                                         // n_ff not whole 64-blocks
      CHECK(!native_fmt(16, 16, 2560, 1024, &f, &err) && err.find("exceed") != std::string::npos);   // h 4*292 > kNativeHBytes
      CHECK(!native_fmt(42, 42, 4096, 640, &f, &err) && err.find("exceed") != std::string::npos);    // act > kNativeActBytes
      CHECK(!native_fmt(16, 42, 2560, 640, nullptr, &err)); }
    // gate/up kernel choice: AVX-512 multi-token kernel iff AVX-512, not REF_NO_IQ512, nt >= 2, supported type
    unsetenv("REF_NO_IQ512");
    for (int t : iq) {
        CHECK(!native_use_iq512(t, 1) && !native_use_iq512(t, 0));
        CHECK(native_use_iq512(t, 2) == avx512 && native_use_iq512(t, 7) == avx512);
    }
    CHECK(!native_use_iq512(42, 4) && !native_use_iq512(9, 4));
    setenv("REF_NO_IQ512", "1", 1);
    for (int t : iq) CHECK(!native_use_iq512(t, 4));
    unsetenv("REF_NO_IQ512");
    // mixed expert (i-quant gate/up, Q2_0 down) through both gate/up paths and the down vec_dot
    const uint32_t E = 512, F = 192;
    for (int k = 0; k < 5; ++k) {
        NativeFmt f; CHECK(native_fmt(iq[k], 42, E, F, &f));
        std::vector<uint8_t> blob((size_t)f.bytes);
        for (auto& c : blob) c = (uint8_t)rnd32();
        for (uint64_t off = 0; off < f.down_off; off += bb[k]) { const uint16_t h = (uint16_t)(0x2400 + rnd32() % 0x300); std::memcpy(&blob[off], &h, 2); }
        for (uint64_t off = f.down_off; off < f.bytes; off += 18) { const uint16_t h = (uint16_t)(0x2400 + rnd32() % 0x300); std::memcpy(&blob[off], &h, 2); }
        for (uint32_t nt : {1u, 3u}) {
            std::vector<float> x((size_t)E * nt); for (auto& v : x) v = rndf();
            std::vector<uint8_t> xq((size_t)(nt * f.act_bytes)); CHECK(native_quant_act(f, x.data(), nt, xq.data()));
            // reference: the portable vec_dot per (row, token)
            const kern::Q8KBlock* a = (const kern::Q8KBlock*)xq.data();
            std::vector<float> want((size_t)nt * F);
            for (uint32_t t = 0; t < nt; ++t) for (uint32_t r = 0; r < F; ++r) {
                const float g = native_vec::iq_vec_dot(iq[k], blob.data() + r * f.gu_row, E / 256, a + t * (E / 256), kern::iq512_tables());
                const float u = native_vec::iq_vec_dot(iq[k], blob.data() + f.up_off + r * f.gu_row, E / 256, a + t * (E / 256), kern::iq512_tables());
                want[(size_t)t * F + r] = g / (1.f + std::exp(-g)) * u;
            }
            std::vector<float> got((size_t)nt * F, -777.f), got_ref((size_t)nt * F, -777.f);
            CHECK(native_gu_rows(f, blob.data(), 0, F, xq.data(), nt, got.data(), F));
            setenv("REF_NO_IQ512", "1", 1);
            CHECK(native_gu_rows(f, blob.data(), 0, F, xq.data(), nt, got_ref.data(), F));   // forced vec_dot
            unsetenv("REF_NO_IQ512");
            for (size_t i = 0; i < want.size(); ++i) {
                CHECK(got_ref[i] == want[i]);                                                  // REF_NO_IQ512 is exactly the vec_dot
                CHECK(std::fabs(got[i] - want[i]) <= 1e-4f * (1.f + std::fabs(want[i])));     // the AVX-512 kernel agrees
            }
            if (nt == 1) for (size_t i = 0; i < want.size(); ++i) CHECK(got[i] == want[i]);   // one token: always the vec_dot
            // down: Q2_0 rows of n_ff = 192 against the Q8_1x32-quantized SwiGLU output
            std::vector<uint8_t> hq((size_t)(nt * f.h_bytes)); CHECK(native_quant_h(f, got.data(), nt, hq.data()));
            std::vector<float> out((size_t)nt * E, -777.f);
            CHECK(native_down_rows(f, blob.data(), 5, 300, hq.data(), nt, out.data(), E));
            const int8_t* q = (const int8_t*)hq.data();
            const float* d = (const float*)(hq.data() + (nt * F + 3) / 4 * 4);
            const int32_t* hx = (const int32_t*)(d + nt * (F / 32));
            for (uint32_t t = 0; t < nt; ++t) for (uint32_t r = 0; r < E; ++r) {
                const float o = out[(size_t)t * E + r];
                if (r < 5 || r >= 300) { CHECK(o == -777.f); continue; }
                const float m = q2_model(blob.data() + f.down_off + r * f.d_row, F, q + t * F, d + t * (F / 32), hx + t * (F / 32));
                CHECK(std::fabs(o - m) <= 2e-3f * (1.f + std::fabs(m)));
            }
        }
    }
    // the Q2_0 portable vec_dot equals the independent model
    { const uint32_t n = 256; std::vector<uint8_t> w(18 * 4); for (auto& c : w) c = (uint8_t)rnd32();
      for (int b = 0; b < 4; ++b) { const uint16_t h = (uint16_t)(0x2800 + rnd32() % 0x3FF); std::memcpy(&w[18 * b], &h, 2); }
      std::vector<float> x(n); for (auto& v : x) v = rndf() * 2.f;
      std::vector<int8_t> q(n); std::vector<float> d(n / 32); std::vector<int32_t> hx(n / 32);
      act_quant_any(x.data(), n, q.data(), d.data(), hx.data());
      const float m = q2_model(w.data(), n, q.data(), d.data(), hx.data());
      CHECK(std::fabs(native_vec::q2_0_vec_dot(w.data(), n, q.data(), d.data(), hx.data()) - m) <= 1e-4f * (1.f + std::fabs(m))); }
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;

    // ---- NativeKind <-> ggml type is a bijection on the six supported types; everything else is None ----
    const int types[6] = {42, 16, 17, 18, 21, 22};
    std::set<int> fm;
    for (int t : types) { NativeKind f = native_kind(t); CHECK(f != NativeKind::None); CHECK(native_type_id(f) == t); fm.insert((int)f); }
    CHECK(fm.size() == 6);
    for (int t = -3; t < 120; ++t) { bool sup = false; for (int s : types) sup |= (s == t); if (!sup) CHECK(native_kind(t) == NativeKind::None); }
    CHECK(native_type_id(NativeKind::None) == 0);

    // ---- iq512_supported: exactly the five i-quant types ----
    for (uint32_t t = 0; t < 64; ++t) CHECK(kern::iq512_supported(t) == (t == 16 || t == 17 || t == 18 || t == 21 || t == 22));

    // ---- capacities: one token of the model widths fits, for every format ----
    CHECK(kNativeActBytes == 3200 && kNativeHBytes == 876);
    for (int t : types) {
        NativeKind f = native_kind(t);
        const uint64_t a = native_act_bytes(f, 2560, 1), h = native_act_bytes(f, 640, 1);
        if (f == NativeKind::Q2_0) { CHECK(a == 3200 && h == 800); }
        else { CHECK(a == 10 * 292 && h == 0); }
        CHECK(a <= kNativeActBytes && h <= kNativeHBytes);
    }
    CHECK(native_act_bytes(NativeKind::IQ2_XXS, 768, 1) == 3 * 292 && native_act_bytes(NativeKind::IQ2_XXS, 768, 1) <= kNativeHBytes);
    CHECK(native_act_bytes(NativeKind::Q2_0, 2560, 3) == 3 * 3200 && native_act_bytes(NativeKind::IQ3_S, 512, 4) == 4 * 2 * 292);
    CHECK(native_act_bytes(NativeKind::None, 256, 1) == 0 && native_act_bytes(NativeKind::Q2_0, 33, 1) == 0 && native_act_bytes(NativeKind::IQ2_S, 255, 1) == 0);

    // ---- quantizers: per-block scale = amax/127, |q| <= 127, reconstruction error <= d/2, chunk sums exact ----
    {
        const uint32_t n = 512, nt = 3; std::vector<float> x((size_t)n * nt);
        for (auto& v : x) v = rndf() * 7.f;
        std::vector<kern::Q8KBlock> b((size_t)nt * (n / 256));
        CHECK(native_quant_act(NativeKind::IQ3_S, x.data(), n, nt, b.data()));
        for (uint32_t t = 0; t < nt; ++t) for (uint32_t k = 0; k < n / 256; ++k) {
            const kern::Q8KBlock& q = b[(size_t)t * (n / 256) + k]; const float* xs = &x[(size_t)t * n + k * 256];
            float amax = 0; for (int i = 0; i < 256; ++i) amax = std::fmax(amax, std::fabs(xs[i]));
            CHECK(std::fabs(q.d - amax / 127.f) <= 1e-6f * (1.f + amax));
            for (int i = 0; i < 256; ++i) { CHECK(q.qs[i] >= -127 && q.qs[i] <= 127); CHECK(std::fabs(q.qs[i] * q.d - xs[i]) <= 0.5001f * q.d + 1e-6f); }
            for (int g = 0; g < 16; ++g) { int s = 0; for (int i = 0; i < 16; ++i) s += q.qs[g * 16 + i]; CHECK(q.bsums[g] == s); }
        }
        std::vector<kern::Q8KBlock> bh(b.size());   // the h-quantizer is the same map on the FFN-width vector
        CHECK(native_quant_h(NativeKind::IQ3_S, x.data(), n, nt, bh.data()));
        CHECK(std::memcmp(b.data(), bh.data(), b.size() * sizeof(kern::Q8KBlock)) == 0);
        std::vector<uint8_t> z(3200);
        std::vector<float> zero(2560, 0.f);
        CHECK(native_quant_act(NativeKind::IQ2_XS, zero.data(), 2560, 1, z.data()));   // all-zero input: scale 0, all q 0
        const kern::Q8KBlock* zb = (const kern::Q8KBlock*)z.data();
        for (int k = 0; k < 10; ++k) { CHECK(zb[k].d == 0.f); for (int i = 0; i < 256; ++i) CHECK(zb[k].qs[i] == 0); }
        // rejected calls
        CHECK(!native_quant_act(NativeKind::None, x.data(), 256, 1, b.data()) && !native_quant_act(NativeKind::Q2_0, x.data(), 40, 1, b.data()));
        CHECK(!native_quant_act(NativeKind::IQ2_S, x.data(), 100, 1, b.data()) && !native_quant_act(NativeKind::IQ2_S, nullptr, 256, 1, b.data()));
        CHECK(!native_quant_h(NativeKind::IQ2_S, x.data(), 256, 0, b.data()) && !native_quant_h(NativeKind::Q2_0, x.data(), 64, 1, nullptr));
    }

    // ---- availability gating ----
    CHECK(!native_experts_available(9, 2560, 640) && !native_experts_available(0, 2560, 640));
    CHECK(!native_experts_available(42, 2560 + 32, 0) && !native_experts_available(42, 0, 64) && !native_experts_available(42, 100, 64));
    CHECK(!native_experts_available(16, 2560, 640));   // 640 is not a whole number of 256-blocks: layout invalid
    { const bool q2 = kern::cpu_features().usable() || kern::cpu_features().avx2; CHECK(native_experts_available(42, 2560, 640) == q2); }

    // ---- i-quant row entry points: tables set -> rows equal the scalar model; rejected rows write nothing ----
    {
        // synthetic codebooks (data of the format): arbitrary but fixed magnitudes in [1, 25] for grid tables
        static uint64_t g2xxs[256], g2xs[512], g2s[1024]; static uint32_t g3xxs[256], g3s[512];
        auto mag = []() { return (uint8_t)(1 + rnd32() % 25); };
        for (auto& g : g2xxs) { uint8_t m[8]; for (auto& c : m) c = mag(); std::memcpy(&g, m, 8); }
        for (auto& g : g2xs) { uint8_t m[8]; for (auto& c : m) c = mag(); std::memcpy(&g, m, 8); }
        for (auto& g : g2s) { uint8_t m[8]; for (auto& c : m) c = mag(); std::memcpy(&g, m, 8); }
        for (auto& g : g3xxs) { uint8_t m[4]; for (auto& c : m) c = mag(); std::memcpy(&g, m, 4); }
        for (auto& g : g3s) { uint8_t m[4]; for (auto& c : m) c = mag(); std::memcpy(&g, m, 4); }
        kern::IqTables tb; tb.iq2xxs_grid = g2xxs; tb.iq2xs_grid = g2xs; tb.iq2s_grid = g2s; tb.iq3xxs_grid = g3xxs; tb.iq3s_grid = g3s;
        kern::iq512_set_tables(tb);
        const bool avx512 = cpu_avx512_ok();
        for (int t : types) if (t != 42) CHECK(kern::iq512_tables_ready((uint32_t)t));
        // with the codebooks registered the vec_dot fallback runs on any CPU: availability is the layout alone
        for (int t : types) if (t != 42) CHECK(native_experts_available(t, 2560, 768) == expert_layout(t, 2560, 768).ok);
        if (avx512) {
            // consistency of the three entry points on random blocks: rows of a gate|up matrix, then SwiGLU, then down rows
            const uint32_t E = 512, F = 256, nt = 5;
            for (int t : {16, 17, 18, 21, 22}) {
                const NativeKind f = native_kind(t); const ExpertLayout l = expert_layout(t, E, F); CHECK(l.ok);
                std::vector<uint8_t> blob((size_t)l.bytes);
                for (auto& c : blob) c = (uint8_t)rnd32();
                for (size_t off = 0; off < blob.size(); off += (size_t)(t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 21 ? 110 : 82)) {   // fp16 scale 0.01..0.05: finite, small
                    const uint16_t h = (uint16_t)(0x2400 + (rnd32() % 0x300)); std::memcpy(&blob[off], &h, 2);
                }
                std::vector<float> x((size_t)E * nt); for (auto& v : x) v = rndf();
                std::vector<uint8_t> xq((size_t)native_act_bytes(f, E, nt)); CHECK(native_quant_act(f, x.data(), E, nt, xq.data()));
                std::vector<float> act((size_t)nt * F, -777.f);
                CHECK(native_gu_rows(f, blob.data(), E, F, 3, 40, xq.data(), nt, act.data(), F));
                std::vector<float> g((size_t)nt * F, 0.f), u((size_t)nt * F, 0.f);
                kern::iq512_rows((uint32_t)t, blob.data(), (size_t)l.gu_row_bytes, 3, 40, E / 256, (const kern::Q8KBlock*)xq.data(), nt, g.data(), F);
                kern::iq512_rows((uint32_t)t, blob.data() + l.up_off, (size_t)l.gu_row_bytes, 3, 40, E / 256, (const kern::Q8KBlock*)xq.data(), nt, u.data(), F);
                for (uint32_t tk = 0; tk < nt; ++tk) for (uint32_t r = 0; r < F; ++r) {
                    const float got = act[(size_t)tk * F + r];
                    if (r < 3 || r >= 40) { CHECK(got == -777.f); continue; }
                    const float gv = g[(size_t)tk * F + r], uv = u[(size_t)tk * F + r], ref = gv / (1.f + std::exp(-gv)) * uv;
                    CHECK(std::fabs(got - ref) <= 2e-3f * (1.f + std::fabs(ref)));
                }
                // token independence: one token alone gives the same row values as inside the batch
                std::vector<float> one(F, 0.f);
                kern::iq512_rows((uint32_t)t, blob.data(), (size_t)l.gu_row_bytes, 3, 40, E / 256, (const kern::Q8KBlock*)xq.data() + 3 * (E / 256), 1, one.data(), F);
                for (uint32_t r = 3; r < 40; ++r) CHECK(std::fabs(one[r] - g[(size_t)3 * F + r]) <= 1e-4f * (1.f + std::fabs(one[r])));
                // down rows
                std::vector<float> hq_in((size_t)F * nt); for (auto& v : hq_in) v = rndf();
                std::vector<uint8_t> hq((size_t)native_act_bytes(f, F, nt)); CHECK(native_quant_h(f, hq_in.data(), F, nt, hq.data()));
                std::vector<float> out((size_t)nt * E, -777.f), ref((size_t)nt * E, 0.f);
                CHECK(native_down_rows(f, blob.data(), E, F, 10, 70, hq.data(), nt, out.data(), E));
                kern::iq512_rows((uint32_t)t, blob.data() + l.down_off, (size_t)l.down_row_bytes, 10, 70, F / 256, (const kern::Q8KBlock*)hq.data(), nt, ref.data(), E);
                for (uint32_t tk = 0; tk < nt; ++tk) for (uint32_t r = 0; r < E; ++r) {
                    if (r < 10 || r >= 70) CHECK(out[(size_t)tk * E + r] == -777.f);
                    else CHECK(std::fabs(out[(size_t)tk * E + r] - ref[(size_t)tk * E + r]) <= 1e-5f * (1.f + std::fabs(ref[(size_t)tk * E + r])));
                }
                // rejected calls write nothing
                std::vector<float> keep(act);
                CHECK(!native_gu_rows(f, blob.data(), E, F, 0, F + 1, xq.data(), nt, act.data(), F + 1));
                CHECK(!native_gu_rows(f, blob.data(), E, F, 5, 4, xq.data(), nt, act.data(), F));
                CHECK(!native_gu_rows(f, blob.data(), E, F, 0, F, xq.data(), 0, act.data(), F));
                CHECK(!native_gu_rows(f, blob.data(), E, F, 0, F, xq.data(), nt, act.data(), F - 1));
                CHECK(!native_down_rows(f, blob.data(), E, F, 0, E + 1, hq.data(), nt, out.data(), E + 1));
                CHECK(!native_down_rows(f, nullptr, E, F, 0, 1, hq.data(), nt, out.data(), E));
                CHECK(act == keep);
            }
        }
        two_type_checks(avx512);
    }
    std::printf("checks: %d, failures: %d\n", checks, fails);
    if (fails) { std::printf("FAIL\n"); return 1; }
    std::printf("PASS\n");
    return 0;
}
