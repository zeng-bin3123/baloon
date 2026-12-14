// bf16_gemv_parity: legacy invariant body (unchanged, entry renamed) followed by the unit-34 integration layer.
// bf16_gemv_parity: runs selected invariant checks of k32_gpu_kernels/test_kg.cu on the device (its main is renamed; --selftest is accepted).
#define main orig_test_main
#include "../k32_gpu_kernels/test_kg.cu"
#undef main
static int legacy_main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("bf16_gemv_parity: no GPU device\n"); return 2; }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("bf16_gemv_parity: cannot open GPU 0\n"); return 2; }
    if (cudaStreamCreate(&g_s) != cudaSuccess) { std::printf("stream create failed\n"); return 2; }
    test_dense();
    std::printf("bf16_gemv_parity: checks=%ld failures=%ld\n", (long)g_checks, (long)g_fail);
    if (g_checks == 0 || g_fail != 0) { std::printf("bf16_gemv_parity FAILED\n"); return 1; }
    std::printf("bf16_gemv_parity PASSED\n");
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
IG_UNUSED static double rel_l1(const float* a, const float* b, size_t n) {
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
IG_UNUSED static float ig_bf16_to_f32(uint16_t h) { uint32_t b = (uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; }
IG_UNUSED static uint16_t ig_f32_to_bf16(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
// Double-accumulated reference: y[o] = sum_i bf16(W[o][i]) * x[i].
static void reference(const uint16_t* w, const float* x, float* y, int n_in, int n_out) {
    for (int o = 0; o < n_out; ++o) { double acc = 0; for (int i = 0; i < n_in; ++i) acc += (double)ig_bf16_to_f32(w[(size_t)o * n_in + i]) * x[i]; y[o] = (float)acc; }
}
// ---- routed experts' gate/up (src/kernels/gpu/moe_expert.cu): expert_gate_up against a host reference -----------------
static float eg_bf16(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t eg_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static void expert_gate_up_check() {
    constexpr int NE = 6, MI = 64, HID = 320, TOPK = 3, NT = 2;
    std::mt19937 rng(71); std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<uint16_t> gu((size_t)NE * 2 * MI * HID), x((size_t)NT * HID);
    for (auto& v : gu) v = eg_to_bf16(0.1f * U(rng));
    for (auto& v : x) v = eg_to_bf16(U(rng));
    const std::vector<int32_t> ids = {4, 0, 5, 2, -1, 4};   // token 1 slot 1 is invalid and must give zeros
    uint16_t *dgu, *dx; int32_t* dids; float* dh;
    cudaMalloc((void**)&dgu, gu.size() * 2); cudaMalloc((void**)&dx, x.size() * 2); cudaMalloc((void**)&dids, ids.size() * 4);
    cudaMalloc((void**)&dh, (size_t)NT * TOPK * MI * 4);
    cudaMemcpy(dgu, gu.data(), gu.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    bool ok = baloon::kg::expert_gate_up(dgu, dx, dids, dh, NT, TOPK, MI, HID, NE) == cudaSuccess;
    std::vector<float> h((size_t)NT * TOPK * MI);
    ok = ok && cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (void* p : {(void*)dgu, (void*)dx, (void*)dids, (void*)dh}) cudaFree(p);
    check(ok, "expert_gate_up launches and returns");
    double num = 0, den = 0; bool zeros = true;
    for (int t = 0; t < NT; ++t)
        for (int k = 0; k < TOPK; ++k) {
            const int e = ids[t * TOPK + k];
            for (int r = 0; r < MI; ++r) {
                const float got = h[((size_t)t * TOPK + k) * MI + r];
                if (e < 0) { zeros = zeros && got == 0.f; continue; }
                double g = 0, u = 0;
                for (int i = 0; i < HID; ++i) {
                    const double xi = eg_bf16(x[(size_t)t * HID + i]);
                    g += eg_bf16(gu[((size_t)e * 2 * MI + r) * HID + i]) * xi;
                    u += eg_bf16(gu[((size_t)e * 2 * MI + MI + r) * HID + i]) * xi;
                }
                const double ref = g / (1.0 + std::exp(-g)) * u;
                num += (got - ref) * (got - ref); den += ref * ref;
            }
        }
    const double rel = std::sqrt(num / (den + 1e-300));
    std::printf("  expert_gate_up: rel L2 vs host reference = %.3e\n", rel);
    check(rel < 5e-3, "expert_gate_up: gate rows 0..mi-1, up rows mi..2mi-1 of the selected expert, silu(gate)*up");
    check(zeros, "expert_gate_up: an invalid expert id writes zeros");
}
static void ig_run() {
    std::mt19937 rng(7); std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int n = 64;
    std::vector<uint16_t> I((size_t)n * n, 0); for (int i = 0; i < n; ++i) I[(size_t)i * n + i] = 0x3F80;
    std::vector<float> x(n), y(n); for (auto& v : x) v = U(rng);
    reference(I.data(), x.data(), y.data(), n, n);
    check(rel_l1(y.data(), x.data(), n) == 0.0, "identity matrix returns x exactly");
    const int ni = 256, no = 48;
    std::vector<uint16_t> W((size_t)no * ni); for (auto& v : W) v = ig_f32_to_bf16(U(rng));
    std::vector<float> xx(ni); for (auto& v : xx) v = U(rng);
    std::vector<float> ya(no), yb(no);
    reference(W.data(), xx.data(), ya.data(), ni, no);
    baloon::refk::bf16_gemv(W.data(), xx.data(), yb.data(), ni, no);
    check(rel_l1(yb.data(), ya.data(), no) < 1e-4, "library bf16 gemv matches the double reference");
    std::vector<float> x2(ni), y2(no); for (int i = 0; i < ni; ++i) x2[i] = 2.f * xx[i];
    reference(W.data(), x2.data(), y2.data(), ni, no);
    for (int o = 0; o < no; ++o) ya[o] *= 2.f;
    check(rel_l1(y2.data(), ya.data(), no) < 1e-6, "gemv is linear in x");
    expert_gate_up_check();
}
}  // namespace port
int main(int argc, char** argv) { int rc = port::ig_legacy([&] { return legacy_main(argc, argv); }); port::ig_run(); return port::ig_finish("bf16_gemv_parity", rc); }
