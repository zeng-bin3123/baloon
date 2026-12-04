// gdn_layer_parity.cu — GPU parity tests for the GDN sub-layer BF16-weight kernels
// (uintegration01529aaa82b9): gdn_bf16_conv_step, gdn_gates, gdn_ssm_norm, gdn_sigmoid_gate.
// Each kernel is compared against an independent host reference.  Exit 0 on pass.
#include "baloon/kg_kernels.hpp"
#include "baloon/ilu_gdn_kernels.hpp"
#include "kg_common.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>

static int g_fail = 0, g_pass = 0;
#define GDN_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA err %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
    std::exit(2); } } while (0)
#define GDN_T(cond) do { if (cond) { ++g_pass; } else { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d\n", __FILE__, __LINE__); } } while (0)

static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
static float softplusf(float x) { return x > 20.f ? x : logf(1.f + expf(x)); }

template<typename T>
static T* dev_alloc(size_t n) { T* p = nullptr; GDN_CK(cudaMalloc((void**)&p, n*sizeof(T))); return p; }
template<typename T>
static void dev_put(T* d, const std::vector<T>& h) {
    GDN_CK(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); }
template<typename T>
static std::vector<T> dev_get(T* d, size_t n) {
    GDN_CK(cudaDeviceSynchronize());
    std::vector<T> h(n); GDN_CK(cudaMemcpy(h.data(), d, n*sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static void test_gdn_bf16_conv_step() {
    // C=4 channels, dc=3 (kernel_dim); verify one conv step against host reference
    const int C = 4, dc = 3;
    // conv1d weight: C channels, dc taps each (BF16)
    std::vector<uint16_t> w(C * dc);
    std::vector<float> wf(C * dc);
    for (int i = 0; i < C*dc; ++i) { wf[i] = 0.1f * (i + 1); w[i] = f32_to_bf16(wf[i]); }
    // ring buffer state: C * (dc-1) = C*2 elements, initialised to known values
    std::vector<float> state(C * (dc-1));
    for (int c = 0; c < C; ++c) { state[c*(dc-1)+0] = (float)(c+1); state[c*(dc-1)+1] = (float)-(c+1); }
    // input x
    std::vector<float> x(C);
    for (int c = 0; c < C; ++c) x[c] = 0.5f * (c + 1);

    // host reference matching PyTorch F.conv1d convention:
    // w[c*dc+k] is the tap for the k-th oldest input (k=0: oldest, k=dc-1: current).
    // state[c*(dc-1)+i] holds the i-th oldest value (i=0: oldest = x[T-(dc-1)]).
    // out[c] = w[c*dc+0]*state[0] + w[c*dc+1]*state[1] + ... + w[c*dc+dc-1]*x[c]
    std::vector<float> ref(C);
    for (int c = 0; c < C; ++c) {
        ref[c] = bf16_to_f32(w[c*dc+dc-1]) * x[c];
        for (int i = 0; i < dc-1; ++i)
            ref[c] += bf16_to_f32(w[c*dc+i]) * state[c*(dc-1)+i];
    }

    uint16_t* dw = dev_alloc<uint16_t>(C*dc);
    float* ds = dev_alloc<float>(C*(dc-1));
    float* dx = dev_alloc<float>(C);
    float* dout = dev_alloc<float>(C);
    dev_put(dw, w); dev_put(ds, state); dev_put(dx, x);
    GDN_CK(baloon::kg::gdn_bf16_conv_step(dw, ds, dx, dout, C, dc));
    auto got = dev_get(dout, C);
    for (int c = 0; c < C; ++c)
        GDN_T(fabsf(got[c] - ref[c]) < 1e-3f);
    // bad args
    GDN_T(baloon::kg::gdn_bf16_conv_step(nullptr, ds, dx, dout, C, dc) == cudaErrorInvalidValue);
    GDN_T(baloon::kg::gdn_bf16_conv_step(dw, ds, dx, dout, C, 0) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(ds); cudaFree(dx); cudaFree(dout);
    printf("gdn_layer_parity: gdn_bf16_conv_step done\n");
}

static void test_gdn_gates() {
    // h_v = 4 value heads
    const int h_v = 4;
    std::vector<uint16_t> a_log(h_v), dt_b(h_v);
    std::vector<float> a(h_v), b(h_v);
    for (int h = 0; h < h_v; ++h) {
        a_log[h] = f32_to_bf16(-0.5f * (h+1));
        dt_b[h]  = f32_to_bf16( 0.1f * (h+1));
        a[h] = 0.3f * (h+1); b[h] = -0.2f * (h+1);
    }
    std::vector<float> ref_gate(h_v), ref_beta(h_v);
    for (int h = 0; h < h_v; ++h) {
        ref_gate[h] = -expf(bf16_to_f32(a_log[h])) * softplusf(a[h] + bf16_to_f32(dt_b[h]));
        ref_beta[h] = sigmoidf(b[h]);
    }
    std::vector<float> a_log_f(h_v), dt_b_f(h_v);  // the loader widens these BF16 groups to f32
    for (int h = 0; h < h_v; ++h) { a_log_f[h] = bf16_to_f32(a_log[h]); dt_b_f[h] = bf16_to_f32(dt_b[h]); }
    float* dal = dev_alloc<float>(h_v), *ddt = dev_alloc<float>(h_v);
    float* da = dev_alloc<float>(h_v), *db = dev_alloc<float>(h_v);
    float* dg = dev_alloc<float>(h_v), *dbeta = dev_alloc<float>(h_v);
    dev_put(dal, a_log_f); dev_put(ddt, dt_b_f); dev_put(da, a); dev_put(db, b);
    GDN_CK(baloon::kg::gdn_gates(dal, ddt, da, db, dg, dbeta, h_v));
    auto gg = dev_get(dg, h_v), gb = dev_get(dbeta, h_v);
    for (int h = 0; h < h_v; ++h) {
        GDN_T(fabsf(gg[h]   - ref_gate[h]) < 1e-3f);
        GDN_T(fabsf(gb[h]   - ref_beta[h]) < 1e-4f);
    }
    GDN_T(baloon::kg::gdn_gates(nullptr, ddt, da, db, dg, dbeta, h_v) == cudaErrorInvalidValue);
    cudaFree(dal); cudaFree(ddt); cudaFree(da); cudaFree(db); cudaFree(dg); cudaFree(dbeta);
    printf("gdn_layer_parity: gdn_gates done\n");
}

static void test_gdn_ssm_norm() {
    // h_v=2 heads, S=4 state dim; norm_w is all-ones for simple reference
    const int h_v = 2, S = 4;
    std::vector<float> o(h_v * S), nw(S, 1.0f);
    for (int i = 0; i < h_v*S; ++i) o[i] = (float)(i+1) * 0.5f;
    // reference: for each head, normalise by L2 / sqrt(S), then multiply by nw
    std::vector<float> ref(h_v * S);
    const float eps = 1e-6f;
    for (int h = 0; h < h_v; ++h) {
        float ss = 0;
        for (int s = 0; s < S; ++s) ss += o[h*S+s] * o[h*S+s];
        float inv = 1.f / sqrtf(ss / S + eps);
        for (int s = 0; s < S; ++s) ref[h*S+s] = o[h*S+s] * inv * nw[s];
    }
    float* do_ = dev_alloc<float>(h_v*S), *dnw = dev_alloc<float>(S), *dy = dev_alloc<float>(h_v*S);
    dev_put(do_, o); dev_put(dnw, nw);
    GDN_CK(baloon::kg::gdn_ssm_norm(do_, dnw, dy, h_v, S, eps));
    auto got = dev_get(dy, h_v*S);
    for (int i = 0; i < h_v*S; ++i) GDN_T(fabsf(got[i] - ref[i]) < 1e-4f);
    GDN_T(baloon::kg::gdn_ssm_norm(nullptr, dnw, dy, h_v, S, eps) == cudaErrorInvalidValue);
    cudaFree(do_); cudaFree(dnw); cudaFree(dy);
    printf("gdn_layer_parity: gdn_ssm_norm done\n");
}

static void test_gdn_sigmoid_gate() {
    const int64_t N = 8;
    std::vector<float> y(N), z(N);
    for (int i = 0; i < N; ++i) { y[i] = (float)(i+1) * 0.3f; z[i] = (float)(i-3) * 0.5f; }
    std::vector<float> ref(N);
    for (int i = 0; i < N; ++i) ref[i] = y[i] * sigmoidf(z[i]);
    float* dy = dev_alloc<float>(N), *dz = dev_alloc<float>(N);
    dev_put(dy, y); dev_put(dz, z);
    GDN_CK(baloon::kg::gdn_sigmoid_gate(dy, dz, N));
    auto got = dev_get(dy, N);
    for (int i = 0; i < N; ++i) GDN_T(fabsf(got[i] - ref[i]) < 1e-5f);
    GDN_T(baloon::kg::gdn_sigmoid_gate(nullptr, dz, N) == cudaErrorInvalidValue);
    cudaFree(dy); cudaFree(dz);
    printf("gdn_layer_parity: gdn_sigmoid_gate done\n");
}

// test_gdn_ssm_norm_bf16w: per-head RMS norm with BF16 norm.weight (linear_attn.norm.weight).
// Sentence: per-channel RMS norm scale applied to the GDN state output using BF16 norm.weight.
static void test_gdn_ssm_norm_bf16w() {
    const int h_v = 2, S = 8; float eps = 1e-6f;
    std::vector<float> o(h_v * S), ref(h_v * S);
    std::vector<uint16_t> nw(S);
    for (int i = 0; i < (int)nw.size(); ++i) nw[i] = kgc::f_to_bf16(1.0f);
    for (int i = 0; i < (int)o.size(); ++i) o[i] = (float)(i + 1);
    for (int h = 0; h < h_v; ++h) {
        float ss = 0.f;
        for (int s = 0; s < S; ++s) ss += o[h*S+s]*o[h*S+s];
        float inv = 1.0f/sqrtf(ss/(float)S + eps);
        for (int s = 0; s < S; ++s) ref[h*S+s] = o[h*S+s]*inv;
    }
    float* do_ = dev_alloc<float>(h_v*S); uint16_t* dnw = dev_alloc<uint16_t>(S); float* dy = dev_alloc<float>(h_v*S);
    dev_put(do_, o); dev_put(dnw, nw);
    GDN_CK(baloon::kg::gdn_ssm_norm_bf16w(do_, dnw, dy, h_v, S, eps));
    auto got = dev_get(dy, h_v*S);
    for (int i = 0; i < h_v*S; ++i) GDN_T(fabsf(got[i] - ref[i]) < 1e-3f);
    GDN_T(baloon::kg::gdn_ssm_norm_bf16w(nullptr, dnw, dy, h_v, S, eps) == cudaErrorInvalidValue);
    GDN_T(baloon::kg::gdn_ssm_norm_bf16w(do_, nullptr, dy, h_v, S, eps) == cudaErrorInvalidValue);
    cudaFree(do_); cudaFree(dnw); cudaFree(dy);
    printf("gdn_layer_parity: gdn_ssm_norm_bf16w done\n");
}

// test_gdn_bf16_in_proj: projects hidden state to GDN in-projection space via BF16 weight.
// Sentence: projects the hidden state to (qkv, z, a, b) via in_proj_* (in_proj_a shape [32,2048]).
static void test_gdn_bf16_in_proj() {
    const int rows = 4, cols = 8;
    std::vector<uint16_t> w(rows * cols); std::vector<float> x(cols), ref(rows, 0.f);
    for (int i = 0; i < (int)w.size(); ++i) w[i] = kgc::f_to_bf16(0.5f);
    for (int i = 0; i < cols; ++i) x[i] = (float)(i + 1);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) ref[r] += 0.5f * x[c];
    uint16_t* dw = dev_alloc<uint16_t>(rows * cols); float* dx = dev_alloc<float>(cols); float* dy = dev_alloc<float>(rows);
    dev_put(dw, w); dev_put(dx, x);
    GDN_CK(baloon::kg::gdn_bf16_in_proj(dw, dx, dy, rows, cols));
    auto got = dev_get(dy, rows);
    for (int r = 0; r < rows; ++r) GDN_T(fabsf(got[r] - ref[r]) < 1e-2f);
    GDN_T(baloon::kg::gdn_bf16_in_proj(nullptr, dx, dy, rows, cols) == cudaErrorInvalidValue);
    GDN_T(baloon::kg::gdn_bf16_in_proj(dw, nullptr, dy, rows, cols) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    printf("gdn_layer_parity: gdn_bf16_in_proj done\n");
}

// test_gdn_bf16_out_proj: projects gated GDN output back to hidden size via BF16 weight.
// Sentence S6: projects back to hidden size via out_proj (out_proj.weight shape [hidden_size, h_v*S] BF16).
// gdn_bf16_out_proj delegates to bf16_gemv_fp32_mmvf, identical to gdn_bf16_in_proj but on the output side.
static void test_gdn_bf16_out_proj() {
    const int rows = 4, cols = 8;
    std::vector<uint16_t> w(rows * cols); std::vector<float> x(cols), ref(rows, 0.f);
    for (int i = 0; i < (int)w.size(); ++i) w[i] = kgc::f_to_bf16(0.25f);
    for (int i = 0; i < cols; ++i) x[i] = (float)(i + 1);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) ref[r] += 0.25f * x[c];
    uint16_t* dw = dev_alloc<uint16_t>(rows * cols); float* dx = dev_alloc<float>(cols); float* dy = dev_alloc<float>(rows);
    dev_put(dw, w); dev_put(dx, x);
    GDN_CK(baloon::kg::gdn_bf16_out_proj(dw, dx, dy, rows, cols));
    auto got = dev_get(dy, rows);
    for (int r = 0; r < rows; ++r) GDN_T(fabsf(got[r] - ref[r]) < 1e-2f);
    GDN_T(baloon::kg::gdn_bf16_out_proj(nullptr, dx, dy, rows, cols) == cudaErrorInvalidValue);
    GDN_T(baloon::kg::gdn_bf16_out_proj(dw, nullptr, dy, rows, cols) == cudaErrorInvalidValue);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    printf("gdn_layer_parity: gdn_bf16_out_proj done\n");
}

struct Ref {
    int H, hk, hv, S, dc; double eps;
    std::vector<float> Wqkv, Wz, Wa, Wb, Wout, conv, alog, dt, norm;
    std::vector<double> hist, st;   // hist[c][dc-1], st[h][i][j]
    std::vector<double> step(const std::vector<float>& xf) {
        const int nq = hk * S, nv = hv * S, C = 2 * nq + nv, rat = hv / hk;
        std::vector<double> x(xf.begin(), xf.end());
        auto qkv = mv(Wqkv, x, C, H), z = mv(Wz, x, nv, H), a = mv(Wa, x, hv, H), b = mv(Wb, x, hv, H);
        std::vector<double> cv(C);
        for (int c = 0; c < C; ++c) {
            double acc = qkv[c] * conv[(size_t)c * dc + dc - 1];
            for (int i = 0; i < dc - 1; ++i) acc += hist[(size_t)c * (dc - 1) + i] * conv[(size_t)c * dc + i];
            for (int i = 0; i < dc - 2; ++i) hist[(size_t)c * (dc - 1) + i] = hist[(size_t)c * (dc - 1) + i + 1];
            hist[(size_t)c * (dc - 1) + dc - 2] = qkv[c];
            cv[c] = acc * sig(acc);
        }
        for (int r = 0; r < 2 * hk; ++r) {
            double ss = 0; for (int i = 0; i < S; ++i) ss += cv[(size_t)r * S + i] * cv[(size_t)r * S + i];
            const double inv = 1.0 / std::sqrt(ss + eps) * (r < hk ? 1.0 / std::sqrt((double)S) : 1.0);
            for (int i = 0; i < S; ++i) cv[(size_t)r * S + i] *= inv;
        }
        std::vector<double> og(nv);
        for (int h = 0; h < hv; ++h) {
            const int kh = h / rat;
            const double* q = &cv[(size_t)kh * S]; const double* k = &cv[(size_t)nq + kh * S]; const double* v = &cv[(size_t)2 * nq + h * S];
            const double beta = sig(b[h]), dec = std::exp(-std::exp((double)alog[h]) * sp(a[h] + dt[h]));
            double* M = &st[(size_t)h * S * S];
            std::vector<double> o(S, 0.0);
            for (auto i = 0; i < S * S; ++i) M[i] *= dec;
            for (int j = 0; j < S; ++j) {
                double sk = 0; for (int i = 0; i < S; ++i) sk += M[(size_t)i * S + j] * k[i];
                const double d = (v[j] - sk) * beta;
                for (int i = 0; i < S; ++i) { M[(size_t)i * S + j] += k[i] * d; o[j] += M[(size_t)i * S + j] * q[i]; }
            }
            double ss = 0; for (int j = 0; j < S; ++j) ss += o[j] * o[j];
            const double inv = 1.0 / std::sqrt(ss / S + eps);
            for (int j = 0; j < S; ++j) { const double zz = z[(size_t)h * S + j];
                og[(size_t)h * S + j] = o[j] * inv * norm[j] * zz * sig(zz); }
        }
        return mv(Wout, og, H, nv);
    }
};
}  // namespace gdn_full

static void test_gdn_layer_step_full() {
    using namespace gdn_full;
    baloon::kg::GdnDims d; d.hidden = 64; d.h_k = 2; d.h_v = 4; d.S = 128; d.d_conv = 4; d.eps = 1e-6f;
    const int H = d.hidden, hk = d.h_k, hv = d.h_v, S = d.S, dc = d.d_conv, rat = hv / hk;
    const int nq = hk * S, nv = hv * S, C = 2 * nq + nv;
    Rng rng{20261203};
    Ref R{H, hk, hv, S, dc, (double)d.eps};
    R.Wqkv = rnd(rng, (size_t)C * H, 0.2f); R.Wz = rnd(rng, (size_t)nv * H, 0.2f);
    R.Wa = rnd(rng, (size_t)hv * H, 0.2f);  R.Wb = rnd(rng, (size_t)hv * H, 0.2f);
    R.Wout = rnd(rng, (size_t)H * nv, 0.05f); R.conv = rnd(rng, (size_t)C * dc, 0.5f);
    R.alog = rnd(rng, hv, 1.f); R.dt = rnd(rng, hv, 1.f); R.norm = rnd(rng, S, 0.3f);
    for (auto& w : R.norm) w = bf16_to_f32(f32_to_bf16(w + 1.f));
    R.hist.assign((size_t)C * (dc - 1), 0.0); R.st.assign((size_t)hv * S * S, 0.0);
    // loader layout: ported value head p holds model head pi(p)
    auto pi = [&](int p) { return rat * (p % hk) + p / hk; };
    auto Pqkv = R.Wqkv, Pz = R.Wz, Pa = R.Wa, Pb = R.Wb, Pout = R.Wout, Pconv = R.conv, Pal = R.alog, Pdt = R.dt;
    for (int p = 0; p < hv; ++p) {
        const int o = pi(p);
        for (int j = 0; j < S; ++j) {
            const size_t rp = (size_t)2 * nq + (size_t)p * S + j, ro = (size_t)2 * nq + (size_t)o * S + j;
            std::memcpy(&Pqkv[rp * H], &R.Wqkv[ro * H], (size_t)H * 4);
            std::memcpy(&Pconv[rp * dc], &R.conv[ro * dc], (size_t)dc * 4);
            std::memcpy(&Pz[((size_t)p * S + j) * H], &R.Wz[((size_t)o * S + j) * H], (size_t)H * 4);
            for (int r = 0; r < H; ++r) Pout[(size_t)r * nv + (size_t)p * S + j] = R.Wout[(size_t)r * nv + (size_t)o * S + j];
        }
        std::memcpy(&Pa[(size_t)p * H], &R.Wa[(size_t)o * H], (size_t)H * 4);
        std::memcpy(&Pb[(size_t)p * H], &R.Wb[(size_t)o * H], (size_t)H * 4);
        Pal[p] = R.alog[o]; Pdt[p] = R.dt[o];
    }
    auto tobf = [](const std::vector<float>& v) { std::vector<uint16_t> b(v.size()); for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16(v[i]); return b; };
    auto up16 = [&](const std::vector<float>& v) { auto b = tobf(v); uint16_t* p = dev_alloc<uint16_t>(b.size()); dev_put(p, b); return p; };
    auto up32 = [&](const std::vector<float>& v) { float* p = dev_alloc<float>(v.size()); dev_put(p, v); return p; };
    baloon::kg::GdnLayerW wf;  baloon::kg::GdnBf16LayerW wb;
    wf.in_proj_qkv = wb.in_proj_qkv = up16(Pqkv); wf.in_proj_z = wb.in_proj_z = up16(Pz);
    wf.in_proj_a = wb.in_proj_a = up16(Pa);       wf.in_proj_b = wb.in_proj_b = up16(Pb);
    wf.out_proj = wb.out_proj = up16(Pout);
    wf.conv1d = up32(Pconv); wf.A_log = up32(Pal); wf.dt_bias = up32(Pdt); wf.norm = up32(R.norm);
    wb.conv1d = up16(Pconv); wb.A_log = up16(Pal); wb.dt_bias = up16(Pdt); wb.norm = up16(R.norm);
    float *cs[2], *ss[2], *dy = dev_alloc<float>(H), *dx = dev_alloc<float>(H);
    for (int k = 0; k < 2; ++k) {
        cs[k] = dev_alloc<float>((size_t)C * (dc - 1)); ss[k] = dev_alloc<float>((size_t)hv * S * S);
        GDN_CK(cudaMemset(cs[k], 0, (size_t)C * (dc - 1) * 4)); GDN_CK(cudaMemset(ss[k], 0, (size_t)hv * S * S * 4));
    }
    for (int t = 0; t < 4; ++t) {
        const auto x = rnd(rng, H, 1.f);
        const auto ref = R.step(x);
        double mx = 0; for (double v : ref) mx = std::fmax(mx, std::fabs(v));
        dev_put(dx, x);
        for (int k = 0; k < 2; ++k) {
            GDN_CK(k == 0 ? baloon::kg::gdn_layer_step(wf, d, dx, cs[k], ss[k], dy)
                          : baloon::kg::gdn_bf16_layer_step(wb, d, dx, cs[k], ss[k], dy));
            const auto got = dev_get(dy, H);
            double err = 0; for (int i = 0; i < H; ++i) err = std::fmax(err, std::fabs(got[i] - ref[i]));
            GDN_T(mx > 0 && err <= 2e-3 * mx + 1e-6);
            printf("gdn_layer_parity: full sub-layer %s token %d max|ref|=%g max err=%g\n",
                   k == 0 ? "gdn_layer_step" : "gdn_bf16_layer_step", t, mx, err);
        }
    }
    GDN_T(baloon::kg::gdn_layer_step(wf, d, dx, cs[0], ss[0], dx) == cudaErrorInvalidValue);   // y aliases x
    baloon::kg::GdnDims bad = d; bad.S = 64;
    GDN_T(baloon::kg::gdn_layer_step(wf, bad, dx, cs[0], ss[0], dy) == cudaErrorInvalidValue);
    for (const void* p : {(const void*)wf.in_proj_qkv, (const void*)wf.in_proj_z, (const void*)wf.in_proj_a, (const void*)wf.in_proj_b,
                          (const void*)wf.out_proj, (const void*)wf.conv1d, (const void*)wf.A_log, (const void*)wf.dt_bias,
                          (const void*)wf.norm, (const void*)wb.conv1d, (const void*)wb.A_log, (const void*)wb.dt_bias,
                          (const void*)wb.norm, (const void*)dy, (const void*)dx})
        cudaFree(const_cast<void*>(p));
    for (int k = 0; k < 2; ++k) { cudaFree(cs[k]); cudaFree(ss[k]); }
    printf("gdn_layer_parity: full sub-layer done\n");
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        printf("gdn_layer_parity: no GPU\n"); return 2;
    }
    GDN_CK(cudaSetDevice(0));
    test_gdn_bf16_conv_step();
    test_gdn_gates();
    test_gdn_ssm_norm();
    test_gdn_sigmoid_gate();
    test_gdn_ssm_norm_bf16w();
    test_gdn_bf16_in_proj();
    test_gdn_bf16_out_proj();
    test_gdn_layer_step_full();
    printf("gdn_layer_parity: pass=%d fail=%d\n", g_pass, g_fail);
    if (g_fail) { printf("gdn_layer_parity FAILED\n"); return 1; }
    printf("gdn_layer_parity selftest: ok\n"); return 0;
}
