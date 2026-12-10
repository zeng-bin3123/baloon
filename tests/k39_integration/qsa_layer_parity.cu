// qsa_layer_parity.cu — GPU parity tests for the QSA sub-layer BF16-weight kernels
// (uintegration01529aaa82b9).  Each test function covers one sentence of the QSA scope; test_full_attention_step runs
// the whole full_attention sub-layer (qsa_bf16_layer_detail.cuh full_attention_step) for several tokens against a host
// double reference of every step, and test_mrope_equals_neox_for_text checks the M-RoPE == NeoX rope claim.
// Every kernel is compared against an independent host reference.  Exit 0 on pass.
#include "baloon/kg_kernels.hpp"
#include "baloon/f16_bits.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "qsa_bf16_layer_detail.cuh"
namespace ql = baloon::kg::qsa_layer;

static int g_fail = 0, g_pass = 0;
#define QSA_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA err %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
    std::exit(2); } } while (0)
#define QSA_T(cond) do { if (cond) { ++g_pass; } else { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d\n", __FILE__, __LINE__); } } while (0)

static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

template<typename T>
static T* dev_alloc(size_t n) { T* p = nullptr; QSA_CK(cudaMalloc((void**)&p, n*sizeof(T))); return p; }
template<typename T>
static void dev_put_raw(T* d, const T* h, size_t n) { cudaMemcpy(d, h, n*sizeof(T), cudaMemcpyHostToDevice); }
template<typename T>
static void dev_put(T* d, const std::vector<T>& h) {
    QSA_CK(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); }
template<typename T>
static std::vector<T> dev_get(T* d, size_t n) {
    QSA_CK(cudaDeviceSynchronize());
    std::vector<T> h(n); QSA_CK(cudaMemcpy(h.data(), d, n*sizeof(T), cudaMemcpyDeviceToHost));
    return h; }

// ---------------------------------------------------------------------------
// Sentence 1: qsa_bf16_kv_proj — BF16-weight GEMV for k_proj / v_proj
// Host reference: y[r] = sum_c bf16_to_f32(w[r,c]) * x[c]
// ---------------------------------------------------------------------------
static void test_qsa_bf16_kv_proj() {
    // small shape: rows=4, cols=8 (mimics NKV*HD × H with tiny sizes)
    const int rows = 4, cols = 8;
    std::vector<uint16_t> w(rows * cols);
    std::vector<float> x(cols), ref(rows);
    for (int i = 0; i < rows * cols; ++i) w[i] = f32_to_bf16(0.1f * (i + 1));
    for (int i = 0; i < cols; ++i) x[i] = 0.5f * (i + 1);
    // host reference
    for (int r = 0; r < rows; ++r) {
        float a = 0.f;
        for (int c = 0; c < cols; ++c) a += bf16_to_f32(w[r * cols + c]) * x[c];
        ref[r] = a;
    }
    uint16_t* dw = dev_alloc<uint16_t>(rows * cols);
    float* dx = dev_alloc<float>(cols);
    float* dy = dev_alloc<float>(rows);
    dev_put(dw, w); dev_put(dx, x);
    QSA_CK(baloon::kg::qsa_bf16_kv_proj(dw, dx, dy, rows, cols));
    auto got = dev_get(dy, rows);
    for (int r = 0; r < rows; ++r)
        QSA_T(fabsf(got[r] - ref[r]) < 1e-3f);
    // null-pointer guard
    QSA_T(baloon::kg::qsa_bf16_kv_proj(nullptr, dx, dy, rows, cols) == cudaErrorInvalidValue);
    QSA_T(baloon::kg::qsa_bf16_kv_proj(dw, nullptr, dy, rows, cols) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    printf("qsa_layer_parity: qsa_bf16_kv_proj done\n");
}


// ---------------------------------------------------------------------------
// Sentence 2: qsa_bf16_qk_norm — per-head RMS norm with BF16 weight
// Host reference: for each head, x[h,d] = x[h,d] / rms(x[h]) * bf16(w[d])
// ---------------------------------------------------------------------------
static void test_qsa_bf16_qk_norm() {
    const int n_heads = 2, head_dim = 8;
    const float eps = 1e-6f;
    std::vector<float> x(n_heads * head_dim);
    std::vector<uint16_t> w(head_dim);
    for (int i = 0; i < n_heads * head_dim; ++i) x[i] = (float)(i + 1) * 0.3f - 0.5f;
    for (int i = 0; i < head_dim; ++i) w[i] = f32_to_bf16(1.0f + 0.05f * i);
    // host reference
    std::vector<float> ref(x);
    for (int h = 0; h < n_heads; ++h) {
        float ss = 0.f;
        for (int d = 0; d < head_dim; ++d) ss += ref[h*head_dim+d] * ref[h*head_dim+d];
        float inv = 1.f / sqrtf(ss / (float)head_dim + eps);
        for (int d = 0; d < head_dim; ++d)
            ref[h*head_dim+d] = ref[h*head_dim+d] * inv * bf16_to_f32(w[d]);
    }
    float* dx = dev_alloc<float>(n_heads * head_dim);
    std::vector<float> wf(head_dim);
    for (int d = 0; d < head_dim; ++d) wf[d] = bf16_to_f32(w[d]);
    float* dw = dev_alloc<float>(head_dim);
    dev_put(dx, x); dev_put(dw, wf);
    QSA_CK(baloon::kg::qsa_qk_norm(dx, dw, n_heads, head_dim, eps));
    auto got = dev_get(dx, n_heads * head_dim);
    for (int i = 0; i < n_heads * head_dim; ++i)
        QSA_T(fabsf(got[i] - ref[i]) < 1e-3f);
    QSA_T(baloon::kg::qsa_qk_norm(nullptr, dw, n_heads, head_dim, eps) == cudaErrorInvalidValue);
    cudaFree(dx); cudaFree(dw);
    printf("qsa_layer_parity: qsa_bf16_qk_norm done\n");
}

// ---- Sentence 3: qsa_mrope_step ---------------------------------------------------------------
// Applies partial 3-axis mRoPE to 2 heads, head_dim=8, rot=4 (2 rotation frequencies).
// Default sections put every frequency on component 0, so both use pos3[0];
// the rotation is NeoX half-rotation, dim i paired with dim i + rot/2.
static void test_qsa_mrope_step() {
    const int n_heads = 2, head_dim = 8, rot = 4;
    const float theta = 10000.f;
    std::vector<float> x(n_heads * head_dim);
    for (int i = 0; i < (int)x.size(); ++i) x[i] = (float)(i + 1) * 0.5f;
    const std::vector<int> pos3h = {3, 3, 3};
    float* dx = dev_alloc<float>(n_heads * head_dim);
    int*  dp3 = dev_alloc<int>(3);
    dev_put(dx, x); dev_put(dp3, pos3h);
    QSA_CK(baloon::kg::qsa_mrope_step(dx, dp3, n_heads, head_dim, rot, theta));
    auto got = dev_get(dx, n_heads * head_dim);
    // Reference: for each head h, frequency i=0..half-1 within [0,rot), NeoX half-rotation:
    // dim i pairs with dim i + rot/2; inv_freq = theta^(-2i/rot), angle = pos3[0]*inv_freq.
    const int half = rot / 2;
    for (int h = 0; h < n_heads; ++h) {
        for (int i = 0; i < half; ++i) {
            const float inv = powf(theta, -2.f * (float)i / (float)rot);
            const float ang = 3.f * inv;
            const float c = cosf(ang), s = sinf(ang);
            const float x0 = x[h * head_dim + i], x1 = x[h * head_dim + i + half];
            const float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
            QSA_T(fabsf(got[h * head_dim + i]        - r0) < 1e-4f);
            QSA_T(fabsf(got[h * head_dim + i + half] - r1) < 1e-4f);
        }
        // Unrotated tail [rot, head_dim) must be unchanged.
        for (int d = rot; d < head_dim; ++d)
            QSA_T(got[h * head_dim + d] == x[h * head_dim + d]);
    }
    QSA_T(baloon::kg::qsa_mrope_step(nullptr, dp3, n_heads, head_dim, rot, theta) == cudaErrorInvalidValue);
    cudaFree(dx); cudaFree(dp3);
    printf("qsa_layer_parity: qsa_mrope_step done\n");
}

// ---- Sentence 4: qsa_kv_cache_step ------------------------------------------------------------
// Appends 1 KV head (head_dim=4) at pos=0 into a pool with page_size=2 and pool_rows=4.
// Pool layout: row = (table[0] * 1 + 0) * 2 + 0 = 0 for k; v offset by pool_rows/2 = 2.
static void test_qsa_kv_cache_step() {
    const int n_kv = 1, hd = 4, ps = 2;
    const int64_t pool_rows = 4;
    std::vector<float>   k = {1.f, 2.f, 3.f, 4.f};
    std::vector<float>   v = {5.f, 6.f, 7.f, 8.f};
    std::vector<int32_t> tab = {0};
    float*    dk = dev_alloc<float>(n_kv * hd);
    float*    dv = dev_alloc<float>(n_kv * hd);
    uint16_t* dp = dev_alloc<uint16_t>(pool_rows * hd);
    int32_t*  dt = dev_alloc<int32_t>(1);
    QSA_CK(cudaMemset(dp, 0, pool_rows * hd * sizeof(uint16_t)));
    dev_put(dk, k); dev_put(dv, v); dev_put(dt, tab);
    QSA_CK(baloon::kg::qsa_kv_cache_step(dk, dv, dp, dt, 1, 0, n_kv, hd, ps, pool_rows));
    auto pool = dev_get(dp, pool_rows * hd);
    // k → row 0;  v → row 2 (pool_rows/2 = 2)
    // The kernel stores IEEE FP16 (kgc::f_to_f16 = f16bits::f16_from_f32), not BF16 truncation.
    for (int d = 0; d < hd; ++d) {
        const auto f16_k = [](float f){ return baloon::f16bits::f16_from_f32(f); };
        QSA_T(pool[0 * hd + d] == f16_k(k[d]));
        QSA_T(pool[2 * hd + d] == f16_k(v[d]));
    }
    QSA_T(baloon::kg::qsa_kv_cache_step(nullptr, dv, dp, dt, 1, 0, n_kv, hd, ps, pool_rows) == cudaErrorInvalidValue);
    cudaFree(dk); cudaFree(dv); cudaFree(dp); cudaFree(dt);
    printf("qsa_layer_parity: qsa_kv_cache_step done\n");
}

// ---- Sentence 5: qsa_bf16_o_proj --------------------------------------------------------------
// o_proj: w[rows,cols] BF16, x[cols] f32 → y[rows] f32.  Uses same bf16_gemv_fp32_mmvf path.
static void test_qsa_bf16_o_proj() {
    const int rows = 4, cols = 8;
    std::vector<uint16_t> w(rows * cols);
    std::vector<float>    x(cols), ref(rows, 0.f);
    for (int i = 0; i < rows * cols; ++i) {
        uint32_t u = 0x3F800000u + (uint32_t)(i << 16);  // ~1 + small delta
        w[i] = (uint16_t)(u >> 16);
    }
    for (int j = 0; j < cols; ++j) x[j] = (float)(j + 1) * 0.1f;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            uint32_t u = (uint32_t)w[r * cols + c] << 16;
            float wf; memcpy(&wf, &u, 4);
            ref[r] += wf * x[c];
        }
    uint16_t* dw = dev_alloc<uint16_t>(rows * cols);
    float*    dx = dev_alloc<float>(cols);
    float*    dy = dev_alloc<float>(rows);
    dev_put(dw, w); dev_put(dx, x);
    QSA_CK(baloon::kg::qsa_bf16_o_proj(dw, dx, dy, rows, cols));
    auto got = dev_get(dy, rows);
    for (int r = 0; r < rows; ++r) QSA_T(fabsf(got[r] - ref[r]) < 1e-2f);
    QSA_T(baloon::kg::qsa_bf16_o_proj(nullptr, dx, dy, rows, cols) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    printf("qsa_layer_parity: qsa_bf16_o_proj done\n");
}

// ---- full-attention sub-layer steps (qsa_bf16_layer_detail.cuh), at the model's real shapes -----------------------
static uint32_t g_rng = 12345u;
static float frand() { g_rng = g_rng * 1664525u + 1013904223u; return ((g_rng >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
static std::vector<float> rand_vec(size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = a * frand(); return v; }
static std::vector<uint16_t> rand_bf16(size_t n, float a) { std::vector<uint16_t> v(n); for (auto& x : v) x = f32_to_bf16(a * frand()); return v; }
// y = W x in double with W stored bf16 row-major [rows][cols]
static std::vector<double> gemv_ref(const std::vector<uint16_t>& w, const std::vector<float>& x, int rows, int cols) {
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r) { double a = 0; for (int c = 0; c < cols; ++c) a += (double)bf16_to_f32(w[(size_t)r * cols + c]) * x[c]; y[r] = a; }
    return y;
}
// The values to_bf16_kernel (f32_to_bf16_bulk) hands bf16_gemv_warp_kernel: round-to-nearest-even bf16 of each element.
static std::vector<float> bf16_round_vec(const std::vector<float>& x) {
    std::vector<float> r(x.size());
    for (size_t i = 0; i < x.size(); ++i) r[i] = bf16_to_f32(baloon::f16bits::round_f32_to_bf16_bits(x[i]));
    return r;
}
static bool close_rel(double got, double ref, double tol) { return std::fabs(got - ref) <= tol * (1.0 + std::fabs(ref)); }

// Step 1: q and gate come out of q_proj split per head (rows h*512+d and h*512+256+d).
static void test_step1_q_gate_proj() {
    const auto w = rand_bf16((size_t)ql::kQRows * ql::kHidden, 0.05f);
    const auto x = rand_vec(ql::kHidden, 1.0f);
    const auto ref = gemv_ref(w, bf16_round_vec(x), ql::kQRows, ql::kHidden);
    uint16_t* dw = dev_alloc<uint16_t>(w.size()); dev_put(dw, w);
    float* dx = dev_alloc<float>(x.size()); dev_put(dx, x);
    uint16_t* dxb = dev_alloc<uint16_t>(ql::kHidden);
    float* dfull = dev_alloc<float>(ql::kQRows); float* dq = dev_alloc<float>(ql::kQDim); float* dg = dev_alloc<float>(ql::kQDim);
    QSA_CK(ql::q_gate_proj(dw, dx, dxb, dfull, dq, dg, 0));
    // xb holds bf16(x), round-to-nearest-even, for kv_proj
    const auto xb = dev_get(dxb, ql::kHidden);
    int bad_xb = 0;
    for (int i = 0; i < ql::kHidden; ++i) bad_xb += xb[i] != baloon::f16bits::round_f32_to_bf16_bits(x[i]);
    QSA_T(bad_xb == 0);
    cudaFree(dxb);
    const auto q = dev_get(dq, ql::kQDim), g = dev_get(dg, ql::kQDim);
    int bad = 0;
    for (int h = 0; h < ql::kHeads; ++h)
        for (int d = 0; d < ql::kHeadDim; ++d) {
            bad += !close_rel(q[h * 256 + d], ref[ql::q_row(h, d)], 1e-4);
            bad += !close_rel(g[h * 256 + d], ref[ql::gate_row(h, d)], 1e-4);
        }
    QSA_T(bad == 0);
    QSA_T(ql::q_gate_proj(nullptr, dx, reinterpret_cast<uint16_t*>(dq), dfull, dq, dg, 0) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(dx); cudaFree(dfull); cudaFree(dq); cudaFree(dg);
    printf("qsa_layer_parity: step1 q_gate_proj done\n");
}

// ---- the whole full_attention sub-layer against a host double reference ------------------------------------------
// The reference restates the scope's steps in double precision, independently of the device code:
//   xb = bf16(x); q|gate = q_proj.xb split per head (q = rows h*512..+255, gate = the next 256); k = k_proj.xb, v = v_proj.xb;
//   per-head RMSNorm of q (16 heads) and k (2 heads) times the f32 1+w q_norm / k_norm, eps 1e-6;
//   NeoX rope on dims 0..63 of every head, pairs (i, i+32), angle = pos * 1e7^(-2i/64), dims 64..255 untouched;
//   dense causal attention over cells 0..pos, scale 1/16, query head h reading KV head h/8 (K, V as the fp16 the cache
//   stores); attn *= sigmoid(gate); residual += o_proj.bf16(attn).
namespace ref_attn {
constexpr int H = 16, HD = 256, NKV = 2, ROT = 64, HALF = ROT / 2;
constexpr double THETA = 1e7, EPS = 1e-6, SCALE = 1.0 / 16.0;
static double f16_round(double x) {
    return (double)baloon::f16bits::f32_from_f16(baloon::f16bits::f16_from_f32((float)x));
}
// Interleaved M-RoPE (mrope_section [11,11,10], mrope_interleaved=true): frequency i takes axis 1 when i%3==1 and
// i < 3*11, axis 2 when i%3==2 and i < 3*10, axis 0 otherwise.
static int mrope_axis(int i) {
    if (i % 3 == 1 && i < 3 * 11) return 1;
    if (i % 3 == 2 && i < 3 * 10) return 2;
    return 0;
}
static double mrope_angle(int i, const int pos3[3]) { return (double)pos3[mrope_axis(i)] * std::pow(THETA, -2.0 * i / ROT); }
static double neox_angle(int i, int pos) { return (double)pos * std::pow(THETA, -2.0 * i / ROT); }
static void rmsnorm_heads(std::vector<double>& x, int heads, const std::vector<float>& w) {
    for (int h = 0; h < heads; ++h) {
        double ss = 0;
        for (int d = 0; d < HD; ++d) ss += x[h * HD + d] * x[h * HD + d];
        const double inv = 1.0 / std::sqrt(ss / HD + EPS);
        for (int d = 0; d < HD; ++d) x[h * HD + d] = x[h * HD + d] * inv * (double)w[d];
    }
}
static void rope_heads(std::vector<double>& x, int heads, int pos) {
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < HALF; ++i) {
            const double a = neox_angle(i, pos), c = std::cos(a), s = std::sin(a);
            const double x0 = x[h * HD + i], x1 = x[h * HD + i + HALF];
            x[h * HD + i] = x0 * c - x1 * s;
            x[h * HD + i + HALF] = x0 * s + x1 * c;
        }
}
struct Layer {
    std::vector<uint16_t> wq, wk, wv, wo; std::vector<float> qn, kn;
    std::vector<std::vector<double>> K, V;   // per cell: [NKV*HD], fp16-rounded as cached
};
// One token at position pos (= number of cells already cached). Returns y = o_proj . bf16(attn * sigmoid(gate)); the
// normed+roped k and the v of this token are returned through k_out / v_out (before fp16 rounding).
static std::vector<double> step(Layer& L, const std::vector<float>& x, int pos,
                                std::vector<double>& k_out, std::vector<double>& v_out) {
    const auto xb = bf16_round_vec(x);   // the projections read the bf16 activation
    const auto full = gemv_ref(L.wq, xb, 2 * H * HD, 2048);
    std::vector<double> q(H * HD), gate(H * HD);
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < HD; ++d) { q[h * HD + d] = full[h * 2 * HD + d]; gate[h * HD + d] = full[h * 2 * HD + HD + d]; }
    std::vector<double> k = gemv_ref(L.wk, xb, NKV * HD, 2048), v = gemv_ref(L.wv, xb, NKV * HD, 2048);
    rmsnorm_heads(q, H, L.qn); rmsnorm_heads(k, NKV, L.kn);
    rope_heads(q, H, pos); rope_heads(k, NKV, pos);
    k_out = k; v_out = v;
    for (auto& e : k) e = f16_round(e);
    for (auto& e : v) e = f16_round(e);
    L.K.push_back(k); L.V.push_back(v);
    std::vector<float> attn(H * HD);
    for (int h = 0; h < H; ++h) {
        const int kv = h / (H / NKV);
        std::vector<double> sc(pos + 1);
        double mx = -1e300;
        for (int j = 0; j <= pos; ++j) {
            double a = 0;
            for (int d = 0; d < HD; ++d) a += q[h * HD + d] * L.K[j][kv * HD + d];
            sc[j] = a * SCALE; mx = std::max(mx, sc[j]);
        }
        double den = 0;
        for (int j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
        for (int d = 0; d < HD; ++d) {
            double o = 0;
            for (int j = 0; j <= pos; ++j) o += sc[j] / den * L.V[j][kv * HD + d];
            attn[h * HD + d] = (float)(o / (1.0 + std::exp(-gate[h * HD + d])));
        }
    }
    // o_proj reads the gated attention rounded to bf16, as the device path does (to_bf16_kernel then
    // bf16_gemv_warp_kernel); a 1-ulp bf16 tie flip from the device's f32 attention is far below the tolerance.
    return gemv_ref(L.wo, bf16_round_vec(attn), 2048, H * HD);
}
}  // namespace ref_attn

// The model's interleaved M-RoPE equals the NeoX rope on the first 64 dims for text (all three positions = token index),
// and differs once the axes differ, so the equality is not vacuous.

static void test_mrope_equals_neox_for_text() {
    int bad = 0;
    for (int p = 0; p < 4096; p += 37) {
        const int pos3[3] = {p, p, p};
        for (int i = 0; i < ref_attn::HALF; ++i) bad += ref_attn::mrope_angle(i, pos3) != ref_attn::neox_angle(i, p);
    }
    QSA_T(bad == 0);
    const int pos3v[3] = {5, 9, 13};
    QSA_T(ref_attn::mrope_angle(1, pos3v) != ref_attn::neox_angle(1, 5));
    QSA_T(ref_attn::mrope_axis(1) == 1 && ref_attn::mrope_axis(2) == 2 && ref_attn::mrope_axis(31) == 0 && ref_attn::mrope_axis(30) == 0);
    printf("qsa_layer_parity: mrope == neox rope for text done\n");
}

// full_attention_step for tokens 0..T-1 of one layer: the fp16 cache rows of each token's k and v, and the residual
// update y of each token, against ref_attn::step.
static void test_full_attention_step() {
    using namespace ref_attn;
    const int T = 6, page = 16, cap = 64, pages = cap / page;
    const int64_t half = (int64_t)pages * NKV * page, pool_rows = 2 * half;
    Layer L;
    L.wq = rand_bf16((size_t)2 * H * HD * 2048, 0.05f);
    L.wk = rand_bf16((size_t)NKV * HD * 2048, 0.05f);
    L.wv = rand_bf16((size_t)NKV * HD * 2048, 0.05f);
    L.wo = rand_bf16((size_t)2048 * H * HD, 0.02f);
    L.qn = rand_vec(HD, 0.3f); for (auto& e : L.qn) e += 1.0f;   // the f32 1+w copy
    L.kn = rand_vec(HD, 0.3f); for (auto& e : L.kn) e += 1.0f;
    uint16_t *dq = dev_alloc<uint16_t>(L.wq.size()), *dk = dev_alloc<uint16_t>(L.wk.size()),
             *dv = dev_alloc<uint16_t>(L.wv.size()), *dwo = dev_alloc<uint16_t>(L.wo.size());
    float *dqn = dev_alloc<float>(HD), *dkn = dev_alloc<float>(HD);
    dev_put(dq, L.wq); dev_put(dk, L.wk); dev_put(dv, L.wv); dev_put(dwo, L.wo); dev_put(dqn, L.qn); dev_put(dkn, L.kn);
    ql::AttnLayerWeights w{dq, dk, dv, dwo, dqn, dkn};

    uint16_t* pool = dev_alloc<uint16_t>((size_t)pool_rows * HD);
    QSA_CK(cudaMemset(pool, 0, (size_t)pool_rows * HD * sizeof(uint16_t)));
    std::vector<int32_t> table(pages), ids(cap), nids = {cap};
    for (int p = 0; p < pages; ++p) table[p] = p;
    for (int c = 0; c < cap; ++c) ids[c] = c;
    int32_t *dtable = dev_alloc<int32_t>(pages), *dids = dev_alloc<int32_t>(cap), *dnids = dev_alloc<int32_t>(1);
    dev_put(dtable, table); dev_put(dids, ids); dev_put(dnids, nids);
    ql::AttnLayerCache c{pool, dtable, pages, pool_rows, page, cap};

    const size_t padn = (size_t)ql::kNKV * ql::kAttnG * ql::kHeadDim;
    float* rope = dev_alloc<float>((size_t)cap * HALF * 2);
    QSA_CK(baloon::kg::build_rope_table(rope, cap, ROT, (float)THETA));
    ql::AttnWork b{};
    b.qfull = dev_alloc<float>(ql::kQRows); b.q = dev_alloc<float>(ql::kQDim); b.gate = dev_alloc<float>(ql::kQDim);
    b.k = dev_alloc<float>(ql::kKVDim); b.v = dev_alloc<float>(ql::kKVDim);
    b.qn = dev_alloc<float>(ql::kQDim); b.kn = dev_alloc<float>(ql::kKVDim);
    b.qpad = dev_alloc<float>(padn); b.out_pad = dev_alloc<float>(padn);
    b.attn = dev_alloc<float>(ql::kQDim); b.y = dev_alloc<float>(ql::kHidden);
    b.scratch = dev_alloc<float>((size_t)baloon::attn_kernels::qsa_scratch_floats(cap, ql::kNKV * ql::kAttnG));
    b.rope_table = rope; b.ids = dids; b.n_ids_dev = dnids;
    b.xb = dev_alloc<uint16_t>(ql::kHidden); b.attnb = dev_alloc<uint16_t>(ql::kQDim);

    float* dx = dev_alloc<float>(ql::kHidden);
    float* dres = dev_alloc<float>(ql::kHidden);
    int bad_y = 0, bad_k = 0, bad_v = 0;
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        const auto x = rand_vec(ql::kHidden, 1.0f);
        const auto r0 = rand_vec(ql::kHidden, 1.0f);
        dev_put(dx, x); dev_put(dres, r0);
        QSA_CK(ql::full_attention_step(w, c, b, dx, dres, t, 0));
        const auto r1 = dev_get(dres, ql::kHidden);
        std::vector<double> kr, vr;
        const auto y = ref_attn::step(L, x, t, kr, vr);
        double ymax = 0; for (double e : y) ymax = std::max(ymax, std::fabs(e));
        for (int i = 0; i < ql::kHidden; ++i) {
            const double err = std::fabs(((double)r1[i] - r0[i]) - y[i]) / (1.0 + ymax);
            worst = std::max(worst, err); bad_y += err > 2e-3;
        }
        // cache rows: row (page*NKV + h)*page_size + slot of the k half and of the v half
        const auto pl = dev_get(pool, (size_t)pool_rows * HD);
        for (int h = 0; h < NKV; ++h) {
            const int64_t row = ((int64_t)(t / page) * NKV + h) * page + t % page;
            for (int d = 0; d < HD; ++d) {
                const double gk = baloon::f16bits::f32_from_f16(pl[row * HD + d]);
                const double gv = baloon::f16bits::f32_from_f16(pl[(half + row) * HD + d]);
                bad_k += std::fabs(gk - kr[h * HD + d]) > 2e-3 * (1.0 + std::fabs(kr[h * HD + d]));
                bad_v += std::fabs(gv - vr[h * HD + d]) > 2e-3 * (1.0 + std::fabs(vr[h * HD + d]));
            }
        }
    }
    QSA_T(bad_k == 0); QSA_T(bad_v == 0); QSA_T(bad_y == 0);
    printf("qsa_layer_parity: full_attention_step T=%d worst rel err %.3g (k bad %d, v bad %d, y bad %d)\n",
           T, worst, bad_k, bad_v, bad_y);
    // rejected inputs: a position outside the cache, a null residual
    QSA_T(ql::full_attention_step(w, c, b, dx, dres, cap, 0) == cudaErrorInvalidValue);
    QSA_T(ql::full_attention_step(w, c, b, dx, nullptr, 0, 0) == cudaErrorInvalidValue);
    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dwo, (void*)dqn, (void*)dkn, (void*)pool, (void*)dtable,
                    (void*)dids, (void*)dnids, (void*)rope, (void*)b.qfull, (void*)b.q, (void*)b.gate, (void*)b.k,
                    (void*)b.v, (void*)b.qn, (void*)b.kn, (void*)b.qpad, (void*)b.out_pad, (void*)b.attn, (void*)b.y,
                    (void*)b.scratch, (void*)b.xb, (void*)b.attnb, (void*)dx, (void*)dres})
        cudaFree(p);
}

// @@gpu-tests-end
int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        printf("qsa_layer_parity: no GPU\n"); return 2;
    }
    QSA_CK(cudaSetDevice(0));
    test_qsa_bf16_kv_proj();
    test_qsa_bf16_qk_norm();
    test_qsa_mrope_step();
    test_qsa_kv_cache_step();
    test_qsa_bf16_o_proj();
    test_step1_q_gate_proj();
    test_mrope_equals_neox_for_text();
    test_full_attention_step();
    printf("qsa_layer_parity: pass=%d fail=%d\n", g_pass, g_fail);
    if (g_fail) { printf("qsa_layer_parity FAILED\n"); return 1; }
    printf("qsa_layer_parity selftest: ok\n"); return 0;
}

