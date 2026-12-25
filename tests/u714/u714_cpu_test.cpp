// u714_cpu_test.cpp - unit u714da3d1c1, CPU half: the AVX2 Q2_0 fallback (src/kernels/cpu/q2_avx2.cpp, built with
// -mavx2 -mf16c -mfma) against independent scalar oracles, and native_fmt's two-type layout / refusals / kernel choice
// (include/baloon/cpu_native_expert.hpp). Exit code 0 only if every check passes.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "baloon/cpu_native_expert.hpp"
#include "baloon/f16_bits.hpp"
#include "baloon/u11_expert.hpp"

namespace q = baloon::u11::q2avx2;
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("[FAIL] " __VA_ARGS__); std::printf("\n"); } } while (0)

static uint32_t rng = 0x9E3779B9u;
static uint32_t nxt() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float frand(float a) { return a * ((float)(nxt() & 0xFFFFFF) / 8388608.0f - 1.0f); }

// ---- scalar oracles ----------------------------------------------------------------------------------------------
static void unpack_ref(const uint8_t* c16, uint8_t out[64]) { for (int i = 0; i < 64; ++i) out[i] = (c16[i / 4] >> (2 * (i % 4))) & 3; }
// Per 32-value chunk: d = amax/127, q = clamp(round-half-away(x * (1/d)), -127, 127), hx = sum q.
static void quant_ref(const float* x, uint32_t n, int8_t* qv, float* d, int32_t* hx) {
    for (uint32_t c = 0; c < n / 32; ++c) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[c * 32 + i]));
        const float dd = amax / 127.f, id = dd != 0.f ? 1.f / dd : 0.f;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            long r = std::lroundf(x[c * 32 + i] * id);
            r = r < -127 ? -127 : r > 127 ? 127 : r;
            qv[c * 32 + i] = (int8_t)r; s += (int32_t)r;
        }
        d[c] = dd; hx[c] = s;
    }
}
// Row dot in double: sum_b wd * sum_chunks xd * sum (code - 1) * q.
static double row_ref(const uint8_t* row, uint32_t nb, const int8_t* qv, const float* xd) {
    double acc = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + 18 * b;
        const double wd = baloon::f16bits::f32_from_f16((uint16_t)(blk[0] | (blk[1] << 8)));
        uint8_t c[64]; unpack_ref(blk + 2, c);
        for (int h = 0; h < 2; ++h) {
            long s = 0;
            for (int i = 0; i < 32; ++i) s += (long)((int)c[h * 32 + i] - 1) * qv[b * 64 + h * 32 + i];
            acc += wd * xd[2 * b + h] * (double)s;
        }
    }
    return acc;
}

static void test_unpack() {
    int bad = 0;
    for (int trial = 0; trial < 4096; ++trial) {
        uint8_t c16[16], a[64], b[64];
        for (auto& v : c16) v = (uint8_t)nxt();
        if (trial == 0) for (auto& v : c16) v = 0xE4;   // all four codes in every byte
        q::unpack64(c16, a); unpack_ref(c16, b);
        bad += std::memcmp(a, b, 64) != 0;
    }
    CHECK(bad == 0, "unpack64: %d of 4096 code vectors out of value order", bad);
    if (!bad) std::printf("[PASS] unpack64: lo = values 0..31, hi = values 32..63, value i = code i%%4 of byte i/4\n");
}

static void test_quant() {
    const uint32_t n = 2560;
    std::vector<float> x(n);
    for (auto& v : x) v = frand(3.f);
    for (int i = 0; i < 32; ++i) x[64 + i] = 0.f;                 // an all-zero chunk: d = 0, q = 0
    for (int i = 0; i < 32; ++i) x[128 + i] = (float)(i - 16) * 0.5f; // exact halves after scaling: ties
    x[160] = 127.f; for (int i = 1; i < 32; ++i) x[160 + i] = (float)(2 * i - 31) * 0.5f;  // amax 127: t = x, half ties
    std::vector<int8_t> qa(n), qb(n); std::vector<float> da(n / 32), db(n / 32); std::vector<int32_t> ha(n / 32), hb(n / 32);
    q::act_quant_q8_1_avx2(x.data(), n, qa.data(), da.data(), ha.data());
    quant_ref(x.data(), n, qb.data(), db.data(), hb.data());
    const bool ok = qa == qb && std::memcmp(da.data(), db.data(), da.size() * 4) == 0 && ha == hb;
    int ties = 0; for (int i = 1; i < 32; ++i) ties += qa[160 + i] == (int8_t)std::lround((2 * i - 31) * 0.5);
    CHECK(ok, "act_quant_q8_1_avx2 differs from the scalar rule");
    CHECK(ties == 31, "half-way values not rounded away from zero (%d/31)", ties);
    CHECK(da[2] == 0.f && ha[2] == 0, "zero chunk must give d = 0, hx = 0");
    if (ok && ties == 31) std::printf("[PASS] act_quant_q8_1_avx2 == scalar rule bit for bit (amax/127, round half away, clamp, hx = sum)\n");
}

static void test_rows() {
    const uint32_t nb = 40, n = nb * 64, R = 24, NT = 9;   // n = 2560
    const uint16_t scales[] = {0x3C00, 0x2E66, 0xB800, 0x1C00, 0x3555};
    std::vector<uint8_t> w((size_t)R * nb * 18);
    for (size_t b = 0; b < (size_t)R * nb; ++b) {
        uint8_t* blk = &w[b * 18];
        const uint16_t s = scales[b % 5]; blk[0] = (uint8_t)s; blk[1] = (uint8_t)(s >> 8);
        for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t)nxt();
    }
    std::vector<float> x((size_t)NT * n);
    for (auto& v : x) v = frand(2.f);
    std::vector<int8_t> qv((size_t)NT * n); std::vector<float> xd((size_t)NT * (n / 32)); std::vector<int32_t> hx((size_t)NT * (n / 32));
    for (uint32_t t = 0; t < NT; ++t)
        q::act_quant_q8_1_avx2(&x[(size_t)t * n], n, &qv[(size_t)t * n], &xd[(size_t)t * (n / 32)], &hx[(size_t)t * (n / 32)]);
    // single token rows() against the double oracle
    double worst = 0;
    for (uint32_t t = 0; t < NT; ++t) {
        std::vector<float> o(R);
        q::rows(w.data(), 0, R, nb, &qv[(size_t)t * n], &xd[(size_t)t * (n / 32)], &hx[(size_t)t * (n / 32)], o.data());
        for (uint32_t r = 0; r < R; ++r) {
            const double ref = row_ref(&w[(size_t)r * nb * 18], nb, &qv[(size_t)t * n], &xd[(size_t)t * (n / 32)]);
            worst = std::fmax(worst, std::fabs(o[r] - ref) / (std::fabs(ref) + 1.0));
        }
    }
    CHECK(worst < 1e-5, "rows vs (code-1) oracle: worst relative error %.3g", worst);
    // multi-token, in groups of MAX_GROUP = 4: every (row, token) equals the single-token result bit for bit
    int mism = 0;
    for (uint32_t nt = 1; nt <= NT; ++nt) {
        std::vector<float> multi((size_t)nt * R, -1.f);
        q::q2_0_gguf_rows_multi_avx2(w.data(), 0, R, nb, nt, qv.data(), n, xd.data(), hx.data(), n / 32, multi.data(), R);
        for (uint32_t t = 0; t < nt; ++t) {
            std::vector<float> o(R);
            q::rows(w.data(), 0, R, nb, &qv[(size_t)t * n], &xd[(size_t)t * (n / 32)], &hx[(size_t)t * (n / 32)], o.data());
            mism += std::memcmp(&multi[(size_t)t * R], o.data(), R * 4) != 0;
        }
    }
    CHECK(mism == 0, "q2_0_gguf_rows_multi_avx2: %d token groups differ from rows()", mism);
    if (worst < 1e-5 && mism == 0)
        std::printf("[PASS] Q2_0 rows: d*(s0*sum c q0 + s1*sum c q1) - d*(hx0+hx1) == (code-1) oracle (rel %.2g); nt=1..9 in groups of 4 == per token\n", worst);
}

static void test_native_fmt() {
    using namespace baloon;
    NativeFmt f; std::string err;
    // Q2_0 both, model shape
    bool ok = native_fmt(42, 42, 2560, 640, &f, &err);
    CHECK(ok && f.gu_row == 720 && f.d_row == 180 && f.up_off == 720ull * 640 && f.down_off == 2 * f.up_off &&
              f.bytes == f.down_off + 180ull * 2560 && f.act_bytes == kNativeActBytes,
          "native_fmt(Q2_0, Q2_0, 2560, 640): %s", err.c_str());
    // i-quant gate/up with Q2_0 down: two types, two row sizes
    ok = native_fmt(16, 42, 2560, 640, &f, &err);
    CHECK(ok && f.gu_row == 660 && f.d_row == 180 && f.act_bytes == 2920, "native_fmt(IQ2_XXS, Q2_0): %s", err.c_str());
    // i-quant down at n_ff = 640 is ragged for its Q8_K activation
    ok = native_fmt(42, 16, 2560, 640, &f, &err);
    CHECK(!ok && err.find("whole blocks") != std::string::npos, "IQ2_XXS down at n_ff 640 must be refused as ragged");
    // missing vec_dot: gate/up named first, then down
    ok = native_fmt(1, 2, 2560, 512, &f, &err);
    CHECK(!ok && err.find("type 1 ") != std::string::npos, "the gate/up type must be named: %s", err.c_str());
    ok = native_fmt(42, 2, 2560, 512, &f, &err);
    CHECK(!ok && err.find("type 2 ") != std::string::npos, "the down type must be named: %s", err.c_str());
    // ragged n_embd
    ok = native_fmt(42, 42, 2560 + 32, 640, &f, &err);
    CHECK(!ok, "n_embd 2592 is not whole Q2_0 blocks");
    // pool buffer: an n_embd whose Q8_1 activation exceeds kNativeActBytes
    ok = native_fmt(42, 42, 2560 + 64, 640, &f, &err);
    CHECK(!ok && err.find("exceed") != std::string::npos, "activation over kNativeActBytes must be refused: %s", err.c_str());
    // kernel choice: one token never takes the AVX-512 multi-token kernel; REF_NO_IQ512 disables it
    CHECK(!native_use_iq512(16, 1), "nt = 1 must take the vec_dot");
    setenv("REF_NO_IQ512", "1", 1);
    CHECK(!native_use_iq512(16, 4), "REF_NO_IQ512 must force the vec_dot");
    unsetenv("REF_NO_IQ512");
    CHECK(!native_use_iq512(42, 4), "Q2_0 is not an AVX-512 i-quant kernel type");
    std::printf("[%s] native_fmt: two-type layout, refusal order (vec_dot -> whole blocks -> pool buffers), kernel choice\n",
                g_fail ? "...." : "PASS");
}

static void test_init_traits() {
    namespace nat = baloon::u11::native;
    nat::init_once(); const int b0 = nat::backend();
    for (int i = 0; i < 64; ++i) nat::init_once();          // call_once: the probe ran once, the answer is stable
    CHECK(nat::backend() == b0 && b0 >= 0 && b0 <= 2, "init_once/backend not stable");
    const nat::FmtTraits q2 = nat::traits(baloon::NativeKind::Q2_0), iq = nat::traits(baloon::NativeKind::IQ2_XXS);
    CHECK(q2.valid && q2.type_id == 42 && q2.block_values == 64 && q2.block_bytes == 18 && q2.act_block == 32 && !q2.q8k,
          "traits(Q2_0)");
    CHECK(iq.valid && iq.type_id == 16 && iq.block_values == 256 && iq.block_bytes == 66 && iq.q8k, "traits(IQ2_XXS)");
    CHECK(!nat::traits(baloon::NativeKind::None).valid, "traits(None) must be invalid");
    std::printf("[PASS] init_once: probe once, backend %d stable over 65 calls; traits per format\n", b0);
}

int main() {
    test_init_traits();
    test_unpack();
    test_quant();
    test_rows();
    test_native_fmt();
    std::printf(g_fail ? "u714 cpu: %d FAILED\n" : "u714 cpu: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
