// test_u0f4c.cu - unit u0f4c0b89be: GPU checks of gr.cu, fused_gr.cu, s_gemv.cu, sampler.cu and verify_window_kernels.cu
// against the theory modules GatedResidualRead, FusedGatedResidual, SFamilyGemv, SamplerChain and VerifyWindowKernels.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/verify_window_kernels.hpp"

namespace baloon { namespace kern {
struct GrWorkspaceDesc { uint64_t off[5]; uint64_t sz[5]; uint64_t total; };
void gr_workspace_init(GrWorkspaceDesc& w, int hc_dim, int hc_lr);
uint64_t gr_workspace_bytes(int n, int hc, int hc_lr);
void gr_set_fp32_activations(bool on);
void gr_set_native_mmvf(bool on);
cudaError_t gr_read(const float* R, const void* w_down, const void* w_gate, const void* w_up, const void* w_inject,
                    const float* gamma, float* mixed, float* inject_out, void* workspace, uint64_t ws_bytes, int n, int hc,
                    int hc_lr, float eps, cudaStream_t s);
cudaError_t gr_write(const float* R, const float* block_out, const float* inject, float* out, int n, int hc, cudaStream_t s);
struct GrMulti {
    const void* R; const void* w_down; const void* w_gate; const void* w_up; const float* w_inject; const float* gamma;
    float* mixed; float* lo; float* inject_out; float eps; int n_tok; bool apply; const float* bo_prev; const float* inj_prev;
};
bool fused_gr_supported(int n_embd, int hc, int hc_lr);
cudaError_t fused_gr_read(const void* R, const void* w_down, const void* w_gate, const void* w_up, const float* w_inject,
                          const float* gamma, float* mixed, float* lo, float* inject_out, float eps, bool apply,
                          const float* bo_prev, const float* inj_prev, cudaStream_t s);
cudaError_t fused_gr_read_multi(const GrMulti* toks, int n_tok, cudaStream_t s);
}}  // namespace baloon::kern

using namespace baloon;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) & 0xffff) / 65536.0f - 0.5f; }
static uint16_t to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + ((u >> 16) & 1) + 0x7FFF) >> 16); }
static float from_bf16(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static float sig(float x) { return 1.f / (1.f + std::exp(-x)); }
template <class T> static T* dev(const std::vector<T>& h) { T* p = nullptr; cudaMalloc(&p, h.size() * sizeof(T)); cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return p; }
template <class T> static std::vector<T> host(const T* d, size_t n) { std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h; }
static bool close(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.f + std::fabs(b)); }

// CPU model of gr_read for one variant (bf16 rounds xn and lo before the GEMVs; fp32 does not).
static void ref_gr_read(const std::vector<float>& R, const std::vector<uint16_t>& wd, const std::vector<uint16_t>& wg,
                        const std::vector<uint16_t>& wi, const std::vector<float>& gamma, int n, int hc, int lr, float eps,
                        bool f32, std::vector<float>& mixed, std::vector<float>& inj) {
    const int D = n * hc;
    std::vector<float> xn(D), act(D), lo(lr), la(lr), gated(D);
    for (int c = 0; c < hc; ++c) {
        double ss = 0; for (int d = 0; d < n; ++d) ss += (double)R[c * n + d] * R[c * n + d];
        const float sc = 1.f / std::sqrt((float)(ss / n) + eps);
        for (int d = 0; d < n; ++d) { xn[c * n + d] = R[c * n + d] * sc * gamma[c * n + d]; act[c * n + d] = f32 ? xn[c * n + d] : from_bf16(to_bf16(xn[c * n + d])); }
    }
    for (int k = 0; k < lr; ++k) { double a = 0; for (int i = 0; i < D; ++i) a += (double)act[i] * from_bf16(wd[(size_t)k * D + i]); lo[k] = (float)a * sig((float)a); la[k] = f32 ? lo[k] : from_bf16(to_bf16(lo[k])); }
    for (int i = 0; i < D; ++i) { double g = 0; for (int k = 0; k < lr; ++k) g += (double)la[k] * from_bf16(wg[(size_t)i * lr + k]); gated[i] = (float)g * sig((float)g); }
    mixed.assign(n, 0.f); for (int d = 0; d < n; ++d) { float s = 0; for (int c = 0; c < hc; ++c) s += gated[c * n + d]; mixed[d] = s / hc; }
    inj.assign(hc, 0.f); for (int c = 0; c < hc; ++c) { double a = 0; for (int d = 0; d < n; ++d) a += (double)xn[c * n + d] * from_bf16(wi[c * n + d]); inj[c] = (float)a; }
}

static int test_gr() {
    using namespace kern;
    // Workspace table: five 16-byte-aligned regions xn, xq, lq, gated, lo; real geometry offsets and total.
    GrWorkspaceDesc w; gr_workspace_init(w, 2560 * 4, 320);
    CHECK(w.off[0] == 0 && w.off[1] == 40960 && w.off[2] == 61440 && w.off[3] == 62080 && w.off[4] == 103040 && w.total == 104320);
    CHECK(gr_workspace_bytes(2560, 4, 320) == 104320);
    for (int k = 0; k < 5; ++k) { CHECK(w.off[k] % 16 == 0); if (k < 4) CHECK(w.off[k] + w.sz[k] <= w.off[k + 1]); }
    const int n = 256, hc = 4, lr = 64, D = n * hc; const float eps = 1e-6f;
    std::vector<float> R(D), gamma(D); std::vector<uint16_t> wd((size_t)lr * D), wg((size_t)D * lr), wi(D);
    for (auto& v : R) v = frand() * 4.f; for (auto& v : gamma) v = 1.f + frand();
    for (auto& v : wd) v = to_bf16(frand() * 0.1f); for (auto& v : wg) v = to_bf16(frand() * 0.5f); for (auto& v : wi) v = to_bf16(frand() * 0.1f);
    float* dR = dev(R); float* dg = dev(gamma); uint16_t* dwd = dev(wd); uint16_t* dwg = dev(wg); uint16_t* dwi = dev(wi);
    float *dmix = nullptr, *dinj = nullptr; void* ws = nullptr; const uint64_t need = gr_workspace_bytes(n, hc, lr);
    CU(cudaMalloc(&dmix, n * 4)); CU(cudaMalloc(&dinj, hc * 4)); CU(cudaMalloc(&ws, need));
    // One byte short is refused, exactly enough passes.
    CHECK(gr_read(dR, dwd, dwg, nullptr, dwi, dg, dmix, dinj, ws, need - 1, n, hc, lr, eps, 0) == cudaErrorInvalidValue);
    cudaGetLastError();
    const char* names[3] = {"bf16", "fp32", "native"};
    std::vector<float> outs[3];
    for (int v = 0; v < 3; ++v) {
        gr_set_fp32_activations(v == 1); gr_set_native_mmvf(v == 2);
        CHECK(gr_read(dR, dwd, dwg, nullptr, dwi, dg, dmix, dinj, ws, need, n, hc, lr, eps, 0) == cudaSuccess);
        CU(cudaDeviceSynchronize());
        std::vector<float> rm, ri; ref_gr_read(R, wd, wg, wi, gamma, n, hc, lr, eps, v == 1, rm, ri);
        auto gm = host(dmix, n); auto gi = host(dinj, hc); outs[v] = gm;
        int bad = 0; for (int d = 0; d < n; ++d) bad += !close(gm[d], rm[d], 2e-2f);
        for (int c = 0; c < hc; ++c) bad += !close(gi[c], ri[c], 2e-2f);
        std::printf("gr_read %s: %d mismatches\n", names[v], bad); CHECK(bad == 0);
    }
    gr_set_fp32_activations(false); gr_set_native_mmvf(true);
    // n=255,hc=4 gives hc_dim=1020 (even) — not refused. Use odd hc_lr=63 to trigger the hc_lr&1 guard.
    // The native MMVF guard fires before the workspace-size check, so ws/need from the main geometry are fine.
    CHECK(gr_read(dR, dwd, dwg, nullptr, dwi, dg, dmix, dinj, ws, need, n, hc, 63, eps, 0) == cudaErrorInvalidValue);  // odd hc_lr
    gr_set_native_mmvf(false); cudaGetLastError();
    // gr_write: out = R + block_out * 2σ(inject/hc), same block output for every stream.
    std::vector<float> bo(n), inj(hc); for (auto& v : bo) v = frand(); for (auto& v : inj) v = frand() * 3.f;
    float* dbo = dev(bo); float* di = dev(inj); float* dout = nullptr; CU(cudaMalloc(&dout, D * 4));
    CHECK(gr_write(dR, dbo, di, dout, n, hc, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
    auto go = host(dout, D); int bad = 0;
    for (int i = 0; i < D; ++i) bad += !close(go[i], R[i] + bo[i % n] * (2.f * sig(inj[i / n] / hc)), 1e-5f);
    std::printf("gr_write: %d mismatches\n", bad); CHECK(bad == 0);
    cudaFree(dR); cudaFree(dg); cudaFree(dwd); cudaFree(dwg); cudaFree(dwi); cudaFree(dmix); cudaFree(dinj); cudaFree(ws);
    cudaFree(dbo); cudaFree(di); cudaFree(dout);
    return 0;
}

static int test_fused_validity() {
    using namespace kern;
    CHECK(fused_gr_supported(2560, 4, 320) && !fused_gr_supported(2560, 4, 256) && !fused_gr_supported(2048, 4, 320));
    float* buf = nullptr; CU(cudaMalloc(&buf, 64));
    // apply with inj_prev == inject_out is refused before launch.
    CHECK(fused_gr_read(buf, buf, buf, buf, buf, buf, buf, buf, buf, 1e-6f, true, buf, buf, 0) == cudaErrorInvalidValue);
    GrMulti t[2]; std::memset(t, 0, sizeof t);
    for (int k = 0; k < 2; ++k) { t[k].w_down = buf; t[k].w_gate = buf; t[k].w_up = buf; t[k].w_inject = buf; t[k].gamma = buf; }
    t[1].w_down = buf + 1;   // a token with a different w_down
    CHECK(fused_gr_read_multi(t, 2, 0) == cudaErrorInvalidValue);
    CHECK(fused_gr_read_multi(t, 0, 0) == cudaErrorInvalidValue);
    cudaFree(buf); cudaGetLastError();
    return 0;
}

static int test_s_gemv() {
    using namespace kern;
    uint8_t* c = nullptr; uint16_t* s = nullptr; uint8_t* x = nullptr; float* y = nullptr;
    CU(cudaMalloc(&c, 4096)); CU(cudaMalloc(&s, 4096)); CU(cudaMalloc(&x, 4096)); CU(cudaMalloc(&y, 4096));
    CHECK(s_gemv_q8k(2, c, s, x, y, 256, 4, 4, 0) == cudaErrorInvalidValue);          // S2 never on Q8_K
    CHECK(s_gemv_q8k_split(2, c, s, x, y, (float*)x, 256, 4, 4, 2, 0) == cudaErrorInvalidValue);
    CHECK(s_gemv_q8k(4, c, s, x, y, 640, 4, 4, 0) == cudaErrorInvalidValue);          // 640 % 256 != 0
    CHECK(s_gemv(4, c, s, (const float*)x, y, 256, 4, 3, 0) == cudaErrorInvalidValue); // group of 8 refused
    CHECK(q8k_form_ok(256) && !q8k_form_ok(640));
    cudaFree(c); cudaFree(s); cudaFree(x); cudaFree(y); cudaGetLastError();
    return 0;
}

static int test_sampler() {
    using namespace kern;
    const int V = 8; std::vector<float> lg = {0.f, 3.f, 1.f, 3.f, -2.f, 0.5f, 3.f, -1.f};   // ties -> lowest index (1)
    float* dl = dev(lg); float* ws = nullptr; int32_t* out = nullptr; CU(cudaMalloc(&ws, V * 4)); CU(cudaMalloc(&out, 4));
    SamplerParams p; p.temperature = 0.f; p.repeat_penalty = 1.f; p.last_n = 64;
    CHECK(sample_tokens(dl, 1, V, nullptr, 0, nullptr, p, 1, 0, ws, out, 0) == cudaSuccess);  // neutral penalties, no history
    CU(cudaDeviceSynchronize()); CHECK(host(out, 1)[0] == 1);
    p.repeat_penalty = 1.3f;
    CHECK(sample_tokens(dl, 1, V, nullptr, 0, nullptr, p, 1, 0, ws, out, 0) == cudaErrorInvalidValue);  // penalties w/o history
    p.repeat_penalty = 1.f; p.temperature = 0.8f; p.top_k = 0;
    CHECK(sample_tokens(dl, 1, V, nullptr, 0, nullptr, p, 1, 0, ws, out, 0) == cudaErrorInvalidValue);  // k = 0 refused
    p.top_k = 1;   // k = 1 keeps only the argmax: the draw must return it
    CHECK(sample_tokens(dl, 1, V, nullptr, 0, nullptr, p, 7, 3, ws, out, 0) == cudaSuccess);
    CU(cudaDeviceSynchronize()); CHECK(host(out, 1)[0] == 1);
    cudaFree(dl); cudaFree(ws); cudaFree(out); cudaGetLastError();
    return 0;
}

static int test_window() {
    int32_t* ids = nullptr; int32_t* width = nullptr; CU(cudaMalloc(&ids, 64 * 4)); CU(cudaMalloc(&width, 4));
    const int cases[3][2] = {{100, 16}, {5, 16}, {16, 16}};
    for (auto& cs : cases) {
        const int n_kv = cs[0], win = cs[1];
        CHECK(vwin::window_ids(ids, width, n_kv, win, nullptr) == 0); CU(cudaDeviceSynchronize());
        const int start = n_kv - win > 0 ? n_kv - win : 0, wdt = n_kv - start;
        auto h = host(ids, win); CHECK(host(width, 1)[0] == wdt && wdt <= win);
        for (int j = 0; j < win; ++j) CHECK(h[j] == (j < wdt ? start + j : -1));
    }
    cudaFree(ids); cudaFree(width);
    return 0;
}


// SFamilyGemv numerics: S2 (code-1), S4 (IQ4_NL via the shared table), S8 (int8) against Q8_0 activations and float
// activations, compared with a per-element CPU model (checks the quad-word extraction equals per-element extraction).
static int ref_decode(int bits, uint32_t c) {
    static const int nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return bits == 2 ? (int)c - 1 : bits == 4 ? nl[c & 15] : (int)(int8_t)c;
}
static int test_s_gemv_values() {
    using namespace kern;
    const int n_in = 512, n_out = 37, gs = 5;   // groups of 32
    const uint16_t f16v[3] = {0x3400, 0x3800, 0x3C00};   // 0.25, 0.5, 1.0
    const float f32v[3] = {0.25f, 0.5f, 1.0f};
    for (int bits : {2, 4, 8}) {
        const size_t row_bytes = (size_t)n_in * bits / 8;
        std::vector<uint8_t> codes(row_bytes * n_out); for (auto& b : codes) { rng = rng * 1664525u + 1013904223u; b = (uint8_t)(rng >> 24); }
        std::vector<uint16_t> sc((size_t)n_out * (n_in >> gs)); std::vector<float> scf(sc.size());
        for (size_t i = 0; i < sc.size(); ++i) { const int k = (int)(i % 3); sc[i] = f16v[k]; scf[i] = f32v[k]; }
        std::vector<uint8_t> xq((size_t)(n_in / 32) * 34); std::vector<int8_t> qv(n_in);
        for (int b = 0; b < n_in / 32; ++b) {
            xq[b * 34] = 0x00; xq[b * 34 + 1] = 0x38;   // d = 0.5
            for (int j = 0; j < 32; ++j) { rng = rng * 1664525u + 1013904223u; const int8_t q = (int8_t)((int)(rng >> 25) - 64); qv[b * 32 + j] = q; xq[b * 34 + 2 + j] = (uint8_t)q; }
        }
        std::vector<float> xf(n_in); for (int i = 0; i < n_in; ++i) xf[i] = qv[i] * 0.5f;
        std::vector<float> ref(n_out);
        for (int o = 0; o < n_out; ++o) {
            double a = 0;
            for (int i = 0; i < n_in; ++i) {
                const size_t bit = (size_t)i * bits; const uint32_t c = ((uint32_t)codes[o * row_bytes + (bit >> 3)] >> (bit & 7)) & ((1u << bits) - 1u);
                a += (double)scf[(size_t)o * (n_in >> gs) + (i >> gs)] * ref_decode(bits, c) * xf[i];
            }
            ref[o] = (float)a;
        }
        uint8_t* dc = dev(codes); uint16_t* ds = dev(sc); uint8_t* dx = dev(xq); float* dxf = dev(xf); float *dy = nullptr, *dp = nullptr;
        CU(cudaMalloc(&dy, n_out * 4)); CU(cudaMalloc(&dp, n_out * 4 * 4));
        CHECK(s_gemv_q8_0_split(bits, dc, ds, dx, dy, dp, n_in, n_out, gs, 2, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
        auto g = host(dy, n_out); int bad = 0; for (int o = 0; o < n_out; ++o) bad += !close(g[o], ref[o], 1e-3f);
        std::printf("s_gemv q8_0 S%d: %d mismatches\n", bits, bad); CHECK(bad == 0);
        CHECK(s_gemv(bits, dc, ds, dxf, dy, n_in, n_out, gs, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
        g = host(dy, n_out); bad = 0; for (int o = 0; o < n_out; ++o) bad += !close(g[o], ref[o], 1e-3f);
        std::printf("s_gemv f32 S%d: %d mismatches\n", bits, bad); CHECK(bad == 0);
        cudaFree(dc); cudaFree(ds); cudaFree(dx); cudaFree(dxf); cudaFree(dy); cudaFree(dp);
    }
    return 0;
}

// SamplerChain launch forms: greedy (1024-thread block, vocab > 1024, tie to the lowest index) and the sampled path
// (one thread per token, 70 rows across two 64-thread blocks; top_k = 1 must return each row's argmax).
static int test_sampler_forms() {
    using namespace kern;
    const int rows = 70, V = 5000;
    std::vector<float> lg((size_t)rows * V); std::vector<int> arg(rows);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < V; ++v) lg[(size_t)r * V + v] = frand();
        const int a = (r * 977) % V, b = a + 1 + (r % 50);   // tie at a and b > a
        lg[(size_t)r * V + a] = 9.f; if (b < V) lg[(size_t)r * V + b] = 9.f; arg[r] = a;
    }
    float* dl = dev(lg); float* ws = nullptr; int32_t* out = nullptr;
    CU(cudaMalloc(&ws, (size_t)rows * V * 4)); CU(cudaMalloc(&out, rows * 4));
    SamplerParams p; p.temperature = 0.f; p.repeat_penalty = 1.f;
    CHECK(sample_tokens(dl, rows, V, nullptr, 0, nullptr, p, 1, 0, ws, out, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
    auto h = host(out, rows); int bad = 0; for (int r = 0; r < rows; ++r) bad += h[r] != arg[r];
    std::printf("greedy 1024: %d mismatches\n", bad); CHECK(bad == 0);
    p.temperature = 0.7f; p.top_k = 1;
    CHECK(sample_tokens(dl, rows, V, nullptr, 0, nullptr, p, 5, 11, ws, out, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
    h = host(out, rows); bad = 0; for (int r = 0; r < rows; ++r) bad += h[r] != arg[r];
    std::printf("sampled top_k=1: %d mismatches\n", bad); CHECK(bad == 0);
    p.top_k = 8;   // every pick must be one of the row's 8 largest raw logits
    CHECK(sample_tokens(dl, rows, V, nullptr, 0, nullptr, p, 5, 11, ws, out, 0) == cudaSuccess); CU(cudaDeviceSynchronize());
    h = host(out, rows); bad = 0;
    for (int r = 0; r < rows; ++r) { const float pv = lg[(size_t)r * V + h[r]]; int above = 0; for (int v = 0; v < V; ++v) above += lg[(size_t)r * V + v] > pv; bad += above >= 8; }
    std::printf("sampled top_k=8: %d out of top-k\n", bad); CHECK(bad == 0);
    cudaFree(dl); cudaFree(ws); cudaFree(out);
    return 0;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("no GPU device\n"); return 2; }
    CU(cudaSetDevice(0));
    int r = 0;
    r |= test_gr(); r |= test_fused_validity(); r |= test_s_gemv(); r |= test_sampler(); r |= test_window(); r |= test_s_gemv_values(); r |= test_sampler_forms();
    if (r) return r;
    std::printf(g_fail ? "u0f4c: %d FAILED\n" : "u0f4c: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
