// rope_parity: legacy invariant body (unchanged, entry renamed) followed by the unit-34 integration layer.
// rope_parity: runs selected invariant checks of k32_gpu_kernels/test_kg.cu on the device (its main is renamed; --selftest is accepted).
#define main orig_test_main
#include "../k32_gpu_kernels/test_kg.cu"
#undef main
static int legacy_main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("rope_parity: no GPU device\n"); return 2; }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("rope_parity: cannot open GPU 0\n"); return 2; }
    if (cudaStreamCreate(&g_s) != cudaSuccess) { std::printf("stream create failed\n"); return 2; }
    test_rope_qsa_ple();
    std::printf("rope_parity: checks=%ld failures=%ld\n", (long)g_checks, (long)g_fail);
    if (g_checks == 0 || g_fail != 0) { std::printf("rope_parity FAILED\n"); return 1; }
    std::printf("rope_parity PASSED\n");
    return 0;
}

// ============================================================================================================
// Unit-34 integration layer. Everything below is host-side reference code and invariant checks for this
// executable; the legacy body above keeps running unchanged and its verdict is combined with this one.
// ============================================================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <chrono>
#include <fstream>
#include <numeric>
#include "baloon/port_kernels_ref.hpp"
// The integration layer lives in namespace port, so its definitions carry the reference test names without
// colliding with the legacy body included above.
namespace port {
#define IG_UNUSED [[maybe_unused]]
IG_UNUSED static long ig_checks = 0;
IG_UNUSED static long ig_failures = 0;
IG_UNUSED static void check(bool ok, const char* what) { ++ig_checks; if (!ok) { ++ig_failures; std::printf("  invariant violated: %s\n", what); } }
IG_UNUSED static double ig_rel_l1(const float* a, const float* b, size_t n) {
    double num = 0, den = 0; for (size_t i = 0; i < n; ++i) { num += std::fabs((double)a[i] - (double)b[i]); den += std::fabs((double)b[i]); }
    return den > 0 ? num / den : num;
}

// The legacy body runs unchanged with its output untouched (an external launch tracer may read this process's stdout).
template <class F> IG_UNUSED static int ig_legacy(F f) { return f(); }
IG_UNUSED static int ig_finish(const char* tag, int legacy_rc) {
    std::printf("%s: port-layer checks=%ld violations=%ld legacy_rc=%d\n", tag, ig_checks, ig_failures, legacy_rc);
    if (ig_checks == 0 || ig_failures != 0) { std::printf("%s: port-layer invariants NOT satisfied\n", tag); return 1; }
    if (legacy_rc != 0) return legacy_rc;
    std::printf("%s: port layer PASS\n", tag); return 0;
}
// ---- gated GQA full attention of the model (src/kernels/gpu/gqa_attn.cu) ----------------------------------------------
// split_q_gate must reproduce the per-head [query | gate] split exactly; gqa_attn must match a double reference with a
// causal mask (the cache holds the window's later positions too, which token t must not read).
static void full_attn_check() {
    constexpr int NH = 16, NKV = 2, HD = 256, T = 3, P0 = 34, LEN = P0 + T;
    constexpr float SCALE = 0.0625f;   // 256^-0.5
    std::mt19937 rng(53); std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<float> raw((size_t)T * NH * 2 * HD), K((size_t)LEN * NKV * HD), V((size_t)LEN * NKV * HD);
    for (float& f : raw) f = U(rng);
    for (float& f : K) f = U(rng);
    for (float& f : V) f = U(rng);
    float *draw, *dq, *dg, *dK, *dV, *dout;
    cudaMalloc((void**)&draw, raw.size() * 4); cudaMalloc((void**)&dq, (size_t)T * NH * HD * 4); cudaMalloc((void**)&dg, (size_t)T * NH * HD * 4);
    cudaMalloc((void**)&dK, K.size() * 4); cudaMalloc((void**)&dV, V.size() * 4); cudaMalloc((void**)&dout, (size_t)T * NH * HD * 4);
    cudaMemcpy(draw, raw.data(), raw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice);
    bool ok = baloon::kg::split_q_gate(draw, dq, dg, T, NH, HD) == cudaSuccess;
    ok = ok && baloon::kg::gqa_attn(dq, dg, dK, dV, dout, T, P0, NH, NKV, HD, SCALE) == cudaSuccess;
    std::vector<float> q((size_t)T * NH * HD), g(q.size()), out(q.size());
    ok = ok && cudaMemcpy(q.data(), dq, q.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(g.data(), dg, g.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (float* f : {draw, dq, dg, dK, dV, dout}) cudaFree(f);
    check(ok, "split_q_gate and gqa_attn launch and return");
    bool split_exact = true;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < HD; ++d) {
                const size_t i = ((size_t)t * NH + h) * HD + d, r = ((size_t)t * NH + h) * 2 * HD + d;
                split_exact = split_exact && q[i] == raw[r] && g[i] == raw[r + HD];
            }
    check(split_exact, "split_q_gate: query = first half, gate = second half of every head, bit for bit");
    double num = 0, den = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / NKV), len = P0 + t + 1;
            const float* qh = &raw[((size_t)t * NH + h) * 2 * HD];
            std::vector<double> w(len); double mx = -1e300, sm = 0;
            for (int s = 0; s < len; ++s) {
                double a = 0; for (int d = 0; d < HD; ++d) a += (double)qh[d] * K[((size_t)s * NKV + kvh) * HD + d];
                w[s] = a * SCALE; mx = std::max(mx, w[s]);
            }
            for (int s = 0; s < len; ++s) { w[s] = std::exp(w[s] - mx); sm += w[s]; }
            for (int d = 0; d < HD; ++d) {
                double acc = 0; for (int s = 0; s < len; ++s) acc += w[s] * V[((size_t)s * NKV + kvh) * HD + d];
                const double ref = acc / sm / (1.0 + std::exp(-(double)qh[HD + d]));
                const double e = out[((size_t)t * NH + h) * HD + d] - ref; num += e * e; den += ref * ref;
            }
        }
    const double rel = std::sqrt(num / (den + 1e-300));
    std::printf("  gqa_attn: rel L2 vs double reference = %.3e\n", rel);
    check(rel < 1e-4, "gqa_attn: causal 16-over-2 GQA with sigmoid gate matches the double reference");
}
static void ig_run() {
    std::mt19937 rng(5); std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int hd = 16, half = hd / 2;
    auto cs_sn = [&](float theta, std::vector<float>& cs, std::vector<float>& sn) { cs.assign(half, 0.f); sn.assign(half, 0.f); for (int i = 0; i < half; ++i) { cs[i] = std::cos(theta * (i + 1)); sn[i] = std::sin(theta * (i + 1)); } };
    std::vector<float> x(hd); for (auto& v : x) v = U(rng);
    std::vector<float> cs, sn, y = x;
    cs_sn(0.f, cs, sn); baloon::refk::native_rope_apply(y.data(), 1, hd, hd, cs.data(), sn.data());
    check(ig_rel_l1(y.data(), x.data(), hd) == 0.0, "angle 0 is the identity");
    cs_sn(0.37f, cs, sn); y = x; baloon::refk::native_rope_apply(y.data(), 1, hd, hd, cs.data(), sn.data());
    double n0 = 0, n1 = 0; for (int i = 0; i < hd; ++i) { n0 += (double)x[i] * x[i]; n1 += (double)y[i] * y[i]; }
    check(std::fabs(n0 - n1) < 1e-5 * n0, "rotation preserves the norm");
    std::vector<float> z = x, ca, sa, cb, sb, cab, sab;
    cs_sn(0.2f, ca, sa); cs_sn(0.15f, cb, sb); cs_sn(0.35f, cab, sab);
    baloon::refk::native_rope_apply(z.data(), 1, hd, hd, ca.data(), sa.data());
    baloon::refk::native_rope_apply(z.data(), 1, hd, hd, cb.data(), sb.data());
    std::vector<float> w = x; baloon::refk::native_rope_apply(w.data(), 1, hd, hd, cab.data(), sab.data());
    check(ig_rel_l1(z.data(), w.data(), hd) < 1e-5, "rotations compose: R(a)R(b)=R(a+b)");
    // partial rotation leaves the tail untouched
    std::vector<float> p = x; std::vector<float> c8(4), s8(4); for (int i = 0; i < 4; ++i) { c8[i] = std::cos(0.5f); s8[i] = std::sin(0.5f); }
    baloon::refk::native_rope_apply(p.data(), 1, hd, 8, c8.data(), s8.data());
    check(std::memcmp(p.data() + 8, x.data() + 8, 8 * sizeof(float)) == 0, "dims beyond n_rot are untouched");
    full_attn_check();
}
}  // namespace port
int main(int argc, char** argv) { int rc = port::ig_legacy([&] { return legacy_main(argc, argv); }); port::ig_run(); return port::ig_finish("rope_parity", rc); }
