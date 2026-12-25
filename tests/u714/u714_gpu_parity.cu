// u714_gpu_parity.cu - unit u714da3d1c1, GPU half. Runs on the first visible Iluvatar device:
//   dequant_s2   kg::dequant_s2 (src/kernels/gpu/dequant_q2.cu) and kern::dequant_s2 (src/kernels/cuda/dequant_s2.cu)
//                against the scalar dequantize_q2_0, bitwise, with a non-vacuity gate
//   router       kg::router_top10 (src/kernels/gpu/router_top10_k.cu) against a host rank oracle + its host guards
//   gdn          kern::gdn_step / gdn_conv_step / gdn_l2_norm / gdn_out_norm / gdn_beta_gate (src/kernels/cuda/gdn.cu)
//                against ref/gdn.py-style host transcriptions; every rival reading is first shown observable
//   elementwise  gdn_gate / scale_inplace / silu_inplace / rms_norm_weighted / embedding_gather (elementwise.cu)
// Exit code 0 only if every check passes.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "baloon/artifact_dequant.hpp"
#include "baloon/kern_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "kernels/cuda/elementwise.cu"   // header-style: its launchers are inline (baloon::kern)

namespace baloon { namespace kern { cudaError_t dequant_s2(const void* src, float* dst, int64_t n_blocks, cudaStream_t s); } }

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("[FAIL] " __VA_ARGS__); std::printf("\n"); } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("[FAIL] %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static uint64_t g_rng = 0x2545F4914F6CDD1Dull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }
static float uni(float a, float b) { return a + (b - a) * (float)(rnd() & 0xFFFFFF) / 16777216.0f; }

template <class T> static T* dev(const std::vector<T>& h) {
    T* d = nullptr; CU(cudaMalloc(&d, h.size() * sizeof(T) + 16));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}
template <class T> static std::vector<T> back(const T* d, size_t n) {
    std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h;
}
static double max_rel(const std::vector<float>& a, const std::vector<double>& ref) {
    double m = 0, s = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::fabs(a[i] - ref[i])); s = std::max(s, std::fabs(ref[i])); }
    return m / s;
}
static double max_rel_d(const std::vector<double>& a, const std::vector<double>& ref) {
    double m = 0, s = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::fabs(a[i] - ref[i])); s = std::max(s, std::fabs(ref[i])); }
    return m / s;
}
// A launcher that must abort(): run it in a child; true iff the child died of SIGABRT (it aborts before any CUDA call).
template <class F> static bool aborts(F f) {
    std::fflush(stdout);
    const pid_t p = fork();
    if (p == 0) { std::freopen("/dev/null", "w", stderr); f(); _exit(0); }
    int st = 0; waitpid(p, &st, 0);
    return WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT;
}

// =====================================================================================================================
// dequant_s2
// =====================================================================================================================
static const uint16_t kScales[] = {0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000,
                                   0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400};
static void test_dequant_s2(long long nblk) {
    const int QK = 64;
    std::vector<uint8_t> raw((size_t)nblk * 18);
    for (long long b = 0; b < nblk; ++b) {
        uint8_t* p = &raw[(size_t)b * 18];
        const uint16_t d = kScales[rnd() % 14]; p[0] = (uint8_t)d; p[1] = (uint8_t)(d >> 8);
        for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t)rnd();
    }
    raw[2] = 0xE4;
    std::vector<float> ref((size_t)nblk * QK);
    for (long long b = 0; b < nblk; ++b) baloon::artifact::dequantize_q2_0(&raw[(size_t)b * 18], &ref[(size_t)b * QK]);
    // non-vacuity: all four codes and >= 4 distinct values
    bool seen[4] = {false, false, false, false};
    for (long long b = 0; b < nblk; ++b) for (int j = 0; j < 16; ++j) for (int t = 0; t < 4; ++t) seen[(raw[(size_t)b * 18 + 2 + j] >> (2 * t)) & 3] = true;
    std::vector<float> uniq(ref.begin(), ref.begin() + std::min<size_t>(ref.size(), 4096));
    std::sort(uniq.begin(), uniq.end()); uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const int ncodes = seen[0] + seen[1] + seen[2] + seen[3];
    CHECK(ncodes == 4 && uniq.size() >= 4, "dequant_s2 fixture is vacuous (%d codes, %zu values)", ncodes, uniq.size());

    uint8_t* d_raw = dev(raw);
    float* d_out = nullptr; CU(cudaMalloc(&d_out, ref.size() * 4));
    for (int which = 0; which < 2; ++which) {
        CU(cudaMemset(d_out, 0xFF, ref.size() * 4));
        CU(which == 0 ? baloon::kg::dequant_s2(d_raw, d_out, nblk, 0) : baloon::kern::dequant_s2(d_raw, d_out, nblk, 0));
        CU(cudaDeviceSynchronize());
        const std::vector<float> got = back(d_out, ref.size());
        long long bad = 0, first = -1;
        for (size_t i = 0; i < got.size(); ++i)
            if (std::memcmp(&got[i], &ref[i], 4) != 0) { if (first < 0) first = (long long)i; ++bad; }
        const char* name = which == 0 ? "kg::dequant_s2" : "kern::dequant_s2";
        CHECK(bad == 0, "%s: %lld mismatches, first at block %lld offset %lld (got %g want %g)", name, bad, first / QK, first % QK,
              first >= 0 ? got[first] : 0.f, first >= 0 ? ref[first] : 0.f);
        if (bad == 0) std::printf("[PASS] %s == dequantize_q2_0 bitwise over %lld blocks (%d codes, %zu distinct values)\n", name, nblk, ncodes, uniq.size());
    }
    CHECK(baloon::kg::dequant_s2(d_raw, d_out, 0, 0) == cudaSuccess, "dequant_s2 with 0 blocks must be a no-op");
    CHECK(baloon::kg::dequant_s2(d_raw, d_out, -1, 0) == cudaErrorInvalidValue, "dequant_s2 must reject a negative block count");
    cudaFree(d_raw); cudaFree(d_out);
}

// =====================================================================================================================
// router_top10
// =====================================================================================================================
// Host oracle: the kernel's softmax recipe (float exp, serial float sum in expert order, multiply by the reciprocal),
// selection by rank (value descending, index ascending), renormalisation by max(sum, 2^-14).
static void router_ref(const float* l, int n, int k, int* ids, float* w) {
    float mx = -INFINITY; for (int e = 0; e < n; ++e) mx = std::fmax(mx, l[e]);
    std::vector<float> p(n); float sum = 0.f;
    for (int e = 0; e < n; ++e) { p[e] = std::exp(l[e] - mx); sum += p[e]; }
    const float inv = 1.0f / sum; for (int e = 0; e < n; ++e) p[e] *= inv;
    std::vector<int> ord(n); for (int e = 0; e < n; ++e) ord[e] = e;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] > p[b]; });
    float s = 0.f; for (int i = 0; i < k; ++i) { ids[i] = ord[i]; s += p[ord[i]]; }
    const float sc = s > 6.103515625e-05f ? s : 6.103515625e-05f;
    for (int i = 0; i < k; ++i) w[i] = p[ord[i]] / sc;
}
static void test_router() {
    const int T = 4, n = 512, k = 10;
    std::vector<float> lg((size_t)T * n);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < n; ++e) lg[(size_t)t * n + e] = (float)((int)(rnd() % 64) - 32) * 0.125f;   // steps of 1/8: many exact ties
    for (int e = 0; e < n; ++e) lg[(size_t)3 * n + e] = 0.f;                                         // token 3: all tied
    lg[(size_t)3 * n + 300] = 1.f; lg[(size_t)3 * n + 7] = 1.f;                                      // two tied leaders
    float* d_l = dev(lg); int32_t* d_ids = nullptr; float* d_w = nullptr;
    CU(cudaMalloc(&d_ids, (size_t)T * k * 4)); CU(cudaMalloc(&d_w, (size_t)T * k * 4));
    CU(baloon::kg::router_top10(d_l, T, n, k, d_ids, d_w, 0)); CU(cudaDeviceSynchronize());
    const std::vector<int32_t> ids = back(d_ids, (size_t)T * k); const std::vector<float> w = back(d_w, (size_t)T * k);
    int idbad = 0, ties = 0; double wworst = 0;
    for (int t = 0; t < T; ++t) {
        int ri[64]; float rw[64]; router_ref(&lg[(size_t)t * n], n, k, ri, rw);
        float wsum = 0.f;
        for (int i = 0; i < k; ++i) {
            idbad += ids[(size_t)t * k + i] != ri[i];
            wworst = std::max(wworst, (double)std::fabs(w[(size_t)t * k + i] - rw[i]) / std::fabs(rw[i]));
            wsum += w[(size_t)t * k + i];
            if (i && lg[(size_t)t * n + ri[i]] == lg[(size_t)t * n + ri[i - 1]]) ++ties;
        }
        CHECK(std::fabs(wsum - 1.f) < 1e-5f, "router token %d: renormalised weights sum to %g", t, wsum);
        for (int i = 0; i < k; ++i) for (int j = i + 1; j < k; ++j) CHECK(ids[(size_t)t * k + i] != ids[(size_t)t * k + j], "router token %d: expert selected twice", t);
    }
    CHECK(ties > 0, "router fixture has no ties among the selected experts (vacuous tie-break check)");
    CHECK(ids[(size_t)3 * k] == 7 && ids[(size_t)3 * k + 1] == 300 && ids[(size_t)3 * k + 2] == 0, "router: equal values must select the lowest index first");
    CHECK(idbad == 0 && wworst < 1e-5, "router_top10: %d ids differ from the rank oracle, weights rel err %.3g", idbad, wworst);
    if (idbad == 0 && wworst < 1e-5) std::printf("[PASS] router_top10: %d tokens x %d experts, k=%d == rank oracle (%d ties, weights rel %.2g)\n", T, n, k, ties, wworst);
    // host guards
    CHECK(baloon::kg::router_top10(d_l, T, n, 65, d_ids, d_w, 0) == cudaErrorInvalidValue, "router: k > 64 must be rejected");
    CHECK(baloon::kg::router_top10(d_l, T, 8, 10, d_ids, d_w, 0) == cudaErrorInvalidValue, "router: k > n_expert must be rejected");
    CHECK(baloon::kg::router_top10(d_l, T, 512 * 64 + 1, 10, d_ids, d_w, 0) == cudaErrorInvalidValue, "router: n_expert > 512*64 must be rejected");
    CHECK(baloon::kg::router_top10(d_l, 0, n, k, d_ids, d_w, 0) == cudaErrorInvalidValue, "router: no tokens must be rejected");
    cudaFree(d_l); cudaFree(d_ids); cudaFree(d_w);
}

// =====================================================================================================================
// gdn
// =====================================================================================================================
static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
// ref/gdn.py step on the reference (S, S, h_v) layout; pairing: modulo or interleave; decay before or after the update.
static void gdn_ref(std::vector<double>& st, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                    const std::vector<float>& g, const std::vector<float>& b, std::vector<double>& o, int S, int hk, int hv,
                    bool modulo, bool decay_first) {
    for (int h = 0; h < hv; ++h) {
        const int src = modulo ? h % hk : h / (hv / hk);
        const double dec = std::exp((double)g[h]);
        for (int j = 0; j < S; ++j) {
            auto at = [&](int i) -> double& { return st[((size_t)i * S + j) * hv + h]; };
            if (decay_first) for (int i = 0; i < S; ++i) at(i) *= dec;
            double sk = 0; for (int i = 0; i < S; ++i) sk += at(i) * k[(size_t)src * S + i];
            const double d = ((double)v[(size_t)h * S + j] - sk) * b[h];
            for (int i = 0; i < S; ++i) at(i) += (double)k[(size_t)src * S + i] * d;
            if (!decay_first) for (int i = 0; i < S; ++i) at(i) *= dec;
            double acc = 0; for (int i = 0; i < S; ++i) acc += at(i) * q[(size_t)src * S + i];
            o[(size_t)h * S + j] = acc;
        }
    }
}
static void test_gdn_step() {
    const int S = 128, hk = 16, hv = 48;
    std::vector<float> q((size_t)hk * S), k((size_t)hk * S), v((size_t)hv * S), g(hv), b(hv);
    for (auto& x : q) x = uni(-0.1f, 0.1f);
    for (auto& x : k) x = uni(-0.1f, 0.1f);
    for (auto& x : v) x = uni(-1.f, 1.f);
    for (int h = 0; h < hv; ++h) { const int r = rnd() % 100; g[h] = -(2.f + 4.f * r / 100.f); b[h] = (float)(rnd() % 100) / 100.f; }
    b[0] = 0.9f;
    std::vector<double> st0((size_t)S * S * hv);
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) for (int h = 0; h < hv; ++h)
        st0[((size_t)i * S + j) * hv + h] = 0.001 * (i + 2 * j + 3 * h) - 1.0;
    // the right reading and the two rivals
    std::vector<double> sR = st0, sI = st0, sA = st0, oR((size_t)hv * S), oI((size_t)hv * S), oA((size_t)hv * S);
    gdn_ref(sR, q, k, v, g, b, oR, S, hk, hv, true, true);
    gdn_ref(sI, q, k, v, g, b, oI, S, hk, hv, false, true);
    gdn_ref(sA, q, k, v, g, b, oA, S, hk, hv, true, false);
    const double trapI = max_rel_d(oI, oR), trapA = max_rel_d(sA, sR);
    CHECK(trapI > 0.05 && trapA > 0.05, "gdn traps not observable (interleave %.3g, decay-after %.3g)", trapI, trapA);
    // device layout (S, h_v, S): (i, j, h) at (i*h_v + h)*S + j
    std::vector<float> dst((size_t)S * hv * S);
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) for (int h = 0; h < hv; ++h)
        dst[((size_t)i * hv + h) * S + j] = (float)st0[((size_t)i * S + j) * hv + h];
    float *d_s = dev(dst), *d_q = dev(q), *d_k = dev(k), *d_v = dev(v), *d_g = dev(g), *d_b = dev(b), *d_o = nullptr;
    CU(cudaMalloc(&d_o, (size_t)hv * S * 4));
    CU(baloon::kern::gdn_step(d_s, d_q, d_k, d_v, d_g, d_b, d_o, S, hk, hv, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> o = back(d_o, (size_t)hv * S), s = back(d_s, dst.size());
    std::vector<float> sref_dev_order(s.size()); std::vector<double> sR_dev(s.size());
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) for (int h = 0; h < hv; ++h)
        sR_dev[((size_t)i * hv + h) * S + j] = sR[((size_t)i * S + j) * hv + h];
    const double eo = max_rel(o, oR), es = max_rel(s, sR_dev);
    // __expf is an approximate intrinsic: 1e-4 relative, still 500x below the 5% trap floor
    CHECK(eo < 1e-4 && es < 1e-4, "gdn_step vs ref: o rel %.3g, state rel %.3g", eo, es);
    if (eo < 1e-4 && es < 1e-4)
        std::printf("[PASS] gdn_step S=128 h_k=16 h_v=48 (192 blocks): o rel %.2g, state rel %.2g; traps interleave %.2g, decay-after %.2g\n", eo, es, trapI, trapA);
    // gate = beta = 0 from a zero state is a no-op on the state
    std::vector<float> zs(dst.size(), 0.f), zg(hv, 0.f), zb(hv, 0.f);
    CU(cudaMemcpy(d_s, zs.data(), zs.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_g, zg.data(), hv * 4, cudaMemcpyHostToDevice)); CU(cudaMemcpy(d_b, zb.data(), hv * 4, cudaMemcpyHostToDevice));
    CU(baloon::kern::gdn_step(d_s, d_q, d_k, d_v, d_g, d_b, d_o, S, hk, hv, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> s0 = back(d_s, zs.size());
    CHECK(std::all_of(s0.begin(), s0.end(), [](float x) { return x == 0.f; }), "gdn_step: gate = beta = 0 must leave a zero state zero");
    // guards: non-positive shapes launch nothing, S > 128 aborts
    CU(cudaMemcpy(d_o, oR.data(), 0, cudaMemcpyHostToDevice));
    CHECK(baloon::kern::gdn_step(d_s, d_q, d_k, d_v, d_g, d_b, d_o, 0, hk, hv, 0) == cudaSuccess, "gdn_step S = 0 must be a no-op");
    CHECK(baloon::kern::gdn_step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 128, 0, hv, 0) == cudaSuccess, "gdn_step h_k = 0 must be a no-op");
    CHECK(aborts([&] { baloon::kern::gdn_step(d_s, d_q, d_k, d_v, d_g, d_b, d_o, 256, hk, hv, 0); }), "gdn_step S = 256 must abort");
    cudaFree(d_s); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_b); cudaFree(d_o);
}
static void test_gdn_conv() {
    const int C = 10240, dc = 4, H = dc - 1;
    std::vector<float> stRef((size_t)H * C), kern((size_t)dc * C), x(C);   // reference layouts: (dc-1, C), (dc, C)
    for (auto& a : stRef) a = uni(-1.f, 1.f);
    for (auto& a : kern) a = uni(-0.5f, 0.5f);
    for (auto& a : x) a = uni(-1.f, 1.f);
    std::vector<float> stDev((size_t)C * H), kW((size_t)C * dc);        // device layouts: (C, dc-1), kW[c*dc + i]
    for (int c = 0; c < C; ++c) { for (int i = 0; i < H; ++i) stDev[(size_t)c * H + i] = stRef[(size_t)i * C + c]; for (int i = 0; i < dc; ++i) kW[(size_t)c * dc + i] = kern[(size_t)i * C + c]; }
    std::vector<double> out(C), outT(C);
    for (int c = 0; c < C; ++c) {
        float acc = 0.f, accT = 0.f;
        for (int i = 0; i < H; ++i) { acc += stRef[(size_t)i * C + c] * kern[(size_t)i * C + c]; accT += stRef[(size_t)i * C + c] * kW[(size_t)i * C + c]; }
        acc += x[c] * kern[(size_t)H * C + c]; accT += x[c] * kW[(size_t)H * C + c];
        out[c] = acc; outT[c] = accT;
    }
    std::vector<float> outTf(outT.begin(), outT.end());
    const double trap = max_rel(outTf, out);
    CHECK(trap > 0.05, "conv: transposed weight reading not observable (%.3g)", trap);
    float *d_st = dev(stDev), *d_x = dev(x), *d_w = dev(kW), *d_o = nullptr; CU(cudaMalloc(&d_o, C * 4));
    CU(baloon::kern::gdn_conv_step(d_st, d_x, d_w, d_o, C, dc, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> o = back(d_o, C), st = back(d_st, stDev.size());
    const double e = max_rel(o, out);
    int slide_bad = 0;
    for (int c = 0; c < C; ++c) {   // state slides: drop the oldest row, append x
        slide_bad += st[(size_t)c * H + 0] != stRef[(size_t)1 * C + c];
        slide_bad += st[(size_t)c * H + 1] != stRef[(size_t)2 * C + c];
        slide_bad += st[(size_t)c * H + 2] != x[c];
    }
    CHECK(e < 1e-6 && slide_bad == 0, "gdn_conv_step: out rel %.3g, %d slid state cells wrong", e, slide_bad);
    if (e < 1e-6 && slide_bad == 0) std::printf("[PASS] gdn_conv_step C=%d dc=4: out rel %.2g, state slid (oldest dropped, x appended); transposed-weight trap %.2g\n", C, e, trap);
    CHECK(baloon::kern::gdn_conv_step(nullptr, nullptr, nullptr, nullptr, 0, dc, 0) == cudaSuccess, "gdn_conv_step C = 0 must be a no-op");
    cudaFree(d_st); cudaFree(d_x); cudaFree(d_w); cudaFree(d_o);
}
static void test_gdn_norms() {
    // l2: x / sqrt(sum x^2 + eps), rows 32 x cols 128 with sigma ~ 3 (|x|^2 ~ 1152)
    const int R = 32, Cc = 128; const float eps = 1e-6f;
    std::vector<float> x((size_t)R * Cc); for (auto& a : x) a = uni(-5.2f, 5.2f);
    std::vector<double> ref(x.size()), rival(x.size());
    for (int r = 0; r < R; ++r) {
        double ss = 0; for (int c = 0; c < Cc; ++c) ss += (double)x[(size_t)r * Cc + c] * x[(size_t)r * Cc + c];
        for (int c = 0; c < Cc; ++c) { ref[(size_t)r * Cc + c] = x[(size_t)r * Cc + c] / std::sqrt(ss + eps); rival[(size_t)r * Cc + c] = x[(size_t)r * Cc + c] / std::sqrt(ss / Cc + eps); }
    }
    const double trap = max_rel_d(rival, ref);
    float* d_x = dev(x);
    CU(baloon::kern::gdn_l2_norm(d_x, R, Cc, eps, 0)); CU(cudaDeviceSynchronize());
    const double e = max_rel(back(d_x, x.size()), ref);
    CHECK(trap > 0.05 && e < 1e-6, "gdn_l2_norm: rel %.3g (mean-reading trap %.3g)", e, trap);
    if (trap > 0.05 && e < 1e-6) std::printf("[PASS] gdn_l2_norm 32x128: rel %.2g; the mean reading is %.1fx off\n", e, trap + 1.0);
    CHECK(baloon::kern::gdn_l2_norm(d_x, 0, Cc, eps, 0) == cudaSuccess, "gdn_l2_norm rows = 0 must be a no-op");
    CHECK(aborts([&] { baloon::kern::gdn_l2_norm(d_x, 1, 2048, eps, 0); }), "gdn_l2_norm cols = 2048 must abort");
    cudaFree(d_x);
    // out-norm: o / sqrt(sum o^2 / S + eps) * w * sigmoid(z); rivals: sum divisor, SiLU gate
    const int hv = 48, S = 128;
    std::vector<float> o((size_t)hv * S), z(o.size()), w(S);
    for (auto& a : o) a = uni(-2.f, 2.f);
    for (auto& a : z) a = uni(-3.f, 3.f);
    for (auto& a : w) a = uni(0.5f, 1.5f);
    std::vector<double> yr(o.size()), ysum(o.size()), ysilu(o.size());
    for (int h = 0; h < hv; ++h) {
        double ss = 0; for (int i = 0; i < S; ++i) ss += (double)o[(size_t)h * S + i] * o[(size_t)h * S + i];
        for (int i = 0; i < S; ++i) {
            const size_t a = (size_t)h * S + i; const double sg = sigm(z[a]);
            yr[a] = o[a] / std::sqrt(ss / S + eps) * w[i] * sg;
            ysum[a] = o[a] / std::sqrt(ss + eps) * w[i] * sg;
            ysilu[a] = o[a] / std::sqrt(ss / S + eps) * w[i] * z[a] * sg;
        }
    }
    const double t1 = max_rel_d(ysum, yr), t2 = max_rel_d(ysilu, yr);
    float *d_o = dev(o), *d_z = dev(z), *d_w = dev(w), *d_y = nullptr; CU(cudaMalloc(&d_y, o.size() * 4));
    CU(baloon::kern::gdn_out_norm(d_o, d_z, d_w, d_y, hv, S, eps, 0)); CU(cudaDeviceSynchronize());
    const double e2 = max_rel(back(d_y, o.size()), yr);
    CHECK(t1 > 0.05 && t2 > 0.05 && e2 < 1e-5, "gdn_out_norm: rel %.3g (sum trap %.3g, silu trap %.3g)", e2, t1, t2);
    if (t1 > 0.05 && t2 > 0.05 && e2 < 1e-5) std::printf("[PASS] gdn_out_norm 48x128: rel %.2g; sum-divisor trap %.2g, SiLU-gate trap %.2g\n", e2, t1, t2);
    cudaFree(d_o); cudaFree(d_z); cudaFree(d_w); cudaFree(d_y);
    // beta gate: sigmoid in place for i < n, nothing past n
    std::vector<float> be(64); for (auto& a : be) a = uni(-6.f, 6.f);
    float* d_be = dev(be);
    CU(baloon::kern::gdn_beta_gate(d_be, 48, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> bg = back(d_be, 64);
    double eb = 0; int past = 0;
    for (int i = 0; i < 48; ++i) eb = std::max(eb, std::fabs(bg[i] - sigm(be[i])));
    for (int i = 48; i < 64; ++i) past += bg[i] != be[i];
    CHECK(eb < 1e-6 && past == 0, "gdn_beta_gate: abs err %.3g, %d cells past n changed", eb, past);
    if (eb < 1e-6 && past == 0) std::printf("[PASS] gdn_beta_gate: beta = sigmoid(beta) for 48 heads (abs %.2g), cells past n untouched\n", eb);
    cudaFree(d_be);
}

// =====================================================================================================================
// elementwise glue
// =====================================================================================================================
static void test_elementwise() {
    // gdn_gate: softplus(alpha + dt[h]) * ssm_a[h], every third head past the branch (and past f32 exp overflow)
    const int hv = 48;
    std::vector<float> alpha(hv), dt(hv), sa(hv);
    for (int i = 0; i < hv; ++i) {
        alpha[i] = i % 3 == 0 ? 22.f + 6.f * (i % 17) : uni(-4.f, 4.f);
        dt[i] = uni(-0.5f, 0.5f); sa[i] = -(std::fabs(uni(-2.f, 2.f)) + 0.1f);
    }
    std::vector<double> gref(hv); int large = 0, over = 0;
    for (int i = 0; i < hv; ++i) {
        const double xx = (double)(alpha[i] + dt[i]);
        gref[i] = (xx > 20.0 ? xx : std::log1p(std::exp(xx))) * sa[i];
        large += xx > 20.0; over += xx > 88.0;
    }
    float *d_a = dev(alpha), *d_dt = dev(dt), *d_sa = dev(sa), *d_g = nullptr; CU(cudaMalloc(&d_g, hv * 4));
    CU(baloon::kern::gdn_gate(d_a, d_dt, d_sa, d_g, hv, hv, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> gg = back(d_g, hv);
    const double eg = max_rel(gg, gref);
    const bool decays = std::all_of(gg.begin(), gg.end(), [](float v) { return v <= 0.f && std::isfinite(v); });
    CHECK(large == 16 && over > 0 && eg < 1e-5 && decays, "gdn_gate: rel %.3g, %d large heads, %d past 88, decays %d", eg, large, over, decays);
    if (large == 16 && over > 0 && eg < 1e-5 && decays) std::printf("[PASS] gdn_gate: 16/48 heads take the x > 20 branch (%d past exp overflow), rel %.2g, gate <= 0\n", over, eg);
    cudaFree(d_a); cudaFree(d_dt); cudaFree(d_sa); cudaFree(d_g);
    // scale (exact) and silu
    const int n = 4096; const float sc = 1.0f / std::sqrt(128.0f);
    std::vector<float> xs(n); for (auto& a : xs) a = uni(-8.f, 8.f);
    float* d_s = dev(xs);
    CU(baloon::kern::scale_inplace(d_s, sc, n, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> ys = back(d_s, n); int sbad = 0;
    for (int i = 0; i < n; ++i) sbad += ys[i] != xs[i] * sc;
    CU(cudaMemcpy(d_s, xs.data(), n * 4, cudaMemcpyHostToDevice));
    CU(baloon::kern::silu_inplace(d_s, n, 0)); CU(cudaDeviceSynchronize());
    const std::vector<float> yl = back(d_s, n); std::vector<double> lref(n);
    for (int i = 0; i < n; ++i) lref[i] = xs[i] * sigm(xs[i]);
    const double el = max_rel(yl, lref);
    CHECK(sbad == 0 && el < 1e-6, "scale: %d inexact; silu rel %.3g", sbad, el);
    if (sbad == 0 && el < 1e-6) std::printf("[PASS] scale_inplace exact (x * 1/sqrt(128)); silu_inplace rel %.2g vs double\n", el);
    // f32 -> f16: the device conversion is the host's f16_from_f32 (ties to even, subnormals, overflow)
    std::vector<float> hf(n);
    for (int i = 0; i < n; ++i) hf[i] = uni(-70000.f, 70000.f) * (i % 3 == 0 ? 1e-9f : 1.f);
    hf[0] = 1.0f + 1.0f / 2048.0f;        // exact tie between 1 and 1 + 2^-10: rounds to even (1.0)
    hf[1] = 1.0f + 3.0f / 2048.0f;        // tie that rounds up to the even mantissa
    hf[2] = 3.0e-6f;                      // fp16 subnormal
    hf[3] = 1.0e6f;                       // finite overflow -> inf
    CU(cudaMemcpy(d_s, hf.data(), n * 4, cudaMemcpyHostToDevice));
    uint16_t* d_h = nullptr; CU(cudaMalloc(&d_h, n * 2));
    CU(baloon::kern::f32_to_f16_bulk(d_s, d_h, n, 0)); CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> hh = back(d_h, n); int hbad = 0;
    for (int i = 0; i < n; ++i) hbad += hh[i] != baloon::f16bits::f16_from_f32(hf[i]);
    const bool hcases = hh[0] == 0x3C00 && hh[1] == 0x3C02 && hh[2] != 0 && hh[2] < 0x0400 && hh[3] == 0x7C00;
    CHECK(hbad == 0 && hcases, "f32_to_f16_bulk: %d differ from f16_from_f32 (tie/subnormal/overflow cases %d)", hbad, hcases);
    if (hbad == 0 && hcases) std::printf("[PASS] f32_to_f16_bulk == shared f16_from_f32 on %d values (ties to even, subnormal, overflow to inf)\n", n);
    cudaFree(d_h);
    cudaFree(d_s);
    // rms_norm_weighted: mean divisor, weighted; rivals: sum divisor, no weight; null weight = 1
    const int R = 24, Cc = 256; const float eps = 1e-6f;
    std::vector<float> xr((size_t)R * Cc), wr(Cc);
    for (auto& a : xr) a = uni(-2.f, 2.f);
    for (auto& a : wr) a = uni(0.5f, 1.5f);
    std::vector<double> rr(xr.size()), rsum(xr.size()), rnow(xr.size());
    for (int r = 0; r < R; ++r) {
        double ss = 0; for (int c = 0; c < Cc; ++c) ss += (double)xr[(size_t)r * Cc + c] * xr[(size_t)r * Cc + c];
        for (int c = 0; c < Cc; ++c) {
            const size_t a = (size_t)r * Cc + c, m = std::sqrt(ss / Cc + eps);
            (void)m;
            rr[a] = xr[a] / std::sqrt(ss / Cc + eps) * wr[c];
            rsum[a] = xr[a] / std::sqrt(ss + eps) * wr[c];
            rnow[a] = xr[a] / std::sqrt(ss / Cc + eps);
        }
    }
    const double tsum = max_rel_d(rsum, rr), tnow = max_rel_d(rnow, rr);
    float *d_x = dev(xr), *d_w = dev(wr), *d_y = nullptr; CU(cudaMalloc(&d_y, xr.size() * 4));
    CU(baloon::kern::rms_norm_weighted(d_x, d_w, d_y, R, Cc, eps, 0)); CU(cudaDeviceSynchronize());
    const double er = max_rel(back(d_y, xr.size()), rr);
    CU(baloon::kern::rms_norm_weighted(d_x, nullptr, d_y, R, Cc, eps, 0)); CU(cudaDeviceSynchronize());
    const double en = max_rel(back(d_y, xr.size()), rnow);
    CHECK(tsum > 0.05 && tnow > 0.05 && er < 1e-6 && en < 1e-6, "rms_norm_weighted: rel %.3g, null-w rel %.3g (traps sum %.3g, no-w %.3g)", er, en, tsum, tnow);
    if (tsum > 0.05 && tnow > 0.05 && er < 1e-6 && en < 1e-6)
        std::printf("[PASS] rms_norm_weighted 24x256: rel %.2g, null weight == x1 (rel %.2g); sum-reading trap %.2g (x16), no-weight trap %.2g\n", er, en, tsum, tnow);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    // embedding_gather: widths 2/4/8, groups 16/32/64, lengths 320/2560, with/without offset, 3 rows
    int cases = 0, mism = 0, guard_bad = 0; long fma_diff = 0;
    for (int bits : {2, 4, 8}) for (int group : {16, 32, 64}) for (int len : {320, 2560}) for (int off : {0, 1}) {
        const int per = 8 / bits, rows = 3, rb = len / per, rg = len / group, bias = bits == 2 ? -1 : bits == 4 ? -7 : -16;
        std::vector<uint8_t> codes((size_t)rows * rb); for (auto& c : codes) c = (uint8_t)rnd();
        std::vector<float> scale((size_t)rows * rg), offs((size_t)rows * rg);
        for (auto& s : scale) s = uni(-0.3f, 0.3f);
        for (auto& o : offs) o = uni(-1.f, 1.f);
        uint8_t* d_c = dev(codes); float *d_sc = dev(scale), *d_of = dev(offs), *d_out = nullptr;
        CU(cudaMalloc(&d_out, (size_t)(len + 2) * 4));
        for (int r = 0; r < rows; ++r, ++cases) {
            std::vector<float> init(len + 2, -12345.f);
            CU(cudaMemcpy(d_out, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
            CU(baloon::kern::embedding_gather(d_c + (size_t)r * rb, d_sc + (size_t)r * rg, off ? d_of + (size_t)r * rg : nullptr,
                                             d_out + 1, bits, group, len, bias, 0));
            CU(cudaDeviceSynchronize());
            const std::vector<float> got = back(d_out, len + 2);
            guard_bad += got[0] != -12345.f || got[len + 1] != -12345.f;
            for (int i = 0; i < len; ++i) {
                const int code = (codes[(size_t)r * rb + i / per] >> ((i % per) * bits)) & ((1 << bits) - 1);
                const float s = scale[(size_t)r * rg + i / group], o = off ? offs[(size_t)r * rg + i / group] : 0.f;
                const float prod = ((float)code + (float)bias) * s;
                const float want = prod + o;
                mism += std::memcmp(&got[i + 1], &want, 4) != 0;
                if (off) fma_diff += std::fmaf((float)code + (float)bias, s, o) != want;
            }
        }
        cudaFree(d_c); cudaFree(d_sc); cudaFree(d_of); cudaFree(d_out);
    }
    CHECK(cases == 108 && mism == 0 && guard_bad == 0 && fma_diff > 0, "embedding_gather: %d cases, %d mismatches, %d guard failures, %ld fma witnesses",
          cases, mism, guard_bad, fma_diff);
    if (cases == 108 && mism == 0 && guard_bad == 0 && fma_diff > 0)
        std::printf("[PASS] embedding_gather: 108 row cases bit-exact (unfused (code+bias)*s + o; %ld elements where FMA would differ), guards intact\n", fma_diff);
}

int main(int argc, char** argv) {
    long long blocks = 200000;   // --blocks N: Q2_0 blocks for the dequant_s2 parity (must be positive)
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) blocks = std::atoll(argv[++i]);
    if (blocks <= 0) { std::fprintf(stderr, "--blocks must be positive\n"); return 2; }
    int ndev = 0;
    CU(cudaGetDeviceCount(&ndev));
    CHECK(ndev > 0, "no GPU visible");
    if (ndev == 0) return 1;
    CU(cudaSetDevice(0));
    cudaDeviceProp prop; CU(cudaGetDeviceProperties(&prop, 0));
    std::printf("device 0: %s, %d SMs, warp %d\n", prop.name, prop.multiProcessorCount, prop.warpSize);
    test_dequant_s2(blocks);
    test_router();
    test_gdn_step();
    test_gdn_conv();
    test_gdn_norms();
    test_elementwise();
    std::printf(g_fail ? "u714 gpu: %d FAILED\n" : "u714 gpu: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
