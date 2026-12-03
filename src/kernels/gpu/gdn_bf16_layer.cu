// gdn_bf16_layer.cu — GDN sub-layer entry points that take the BF16 model tensors directly (uintegration01529aaa82b9).
// No kernel is defined here; each entry runs pcd027bc02f's ported kernels:
//   gdn_bf16_in_proj   — in_proj_qkv / in_proj_z / in_proj_a / in_proj_b · x  -> bf16_f32_mmvf_kernel
//   gdn_bf16_conv_step — linear_attn.conv1d.weight [C,1,dc]: widened to f32 (bf16_f32_mmvf_kernel, exact), then the
//                        causal depthwise conv step gdn_conv_kernel (gdn_core.cu); the SiLU that follows is the caller's
//   gdn_ssm_norm_bf16w — linear_attn.norm.weight [S]: widened to f32, then per-head rms_norm_weighted_kernel (ew_ops.cu)
//   gdn_bf16_out_proj  — linear_attn.out_proj · gated output -> bf16_f32_mmvf_kernel
//   gdn_bf16_layer_step — the whole linear_attention layer for one token (see kg_kernels.hpp), on bf16_f32_mmvf_kernel,
//                        conv_silu / l2_norm (gdn_native_pre.cu), scale_kernel, gdn_ab_kernel, step (gdn_native.cu),
//                        rms_norm_weighted_kernel and swiglu_kernel (silu(z) * normed output)
// Declared in baloon/kg_kernels.hpp.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

#include <cmath>
#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

namespace baloon {
namespace kg {

#include "gdn_bf16_layer_detail.cuh"

namespace gdn_bf16_detail {
namespace {
struct Buf { float* p = nullptr; size_t cap = 0; };
using Key = std::tuple<int, cudaStream_t, int>;   // device, stream, slot
std::mutex& mu() { static std::mutex m; return m; }
std::map<Key, Buf>& bufs() { static std::map<Key, Buf> b; return b; }
std::map<int, float*>& ones() { static std::map<int, float*> o; return o; }
int current_device() { int d = 0; return cudaGetDevice(&d) == cudaSuccess ? d : -1; }
}  // namespace

const float* device_one() {
    const int dev = current_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu());
    float*& one = ones()[dev];
    if (!one) {
        float* d = nullptr;
        const float h = 1.0f;
        if (cudaMalloc(&d, sizeof(float)) != cudaSuccess) return nullptr;
        if (cudaMemcpy(d, &h, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return nullptr; }
        one = d;
    }
    return one;
}

float* reserve(int slot, size_t n, cudaStream_t s, bool* fresh) {
    const int dev = current_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu());
    Buf& b = bufs()[Key(dev, s, slot)];
    if (fresh) *fresh = false;
    if (n > b.cap) {
        if (b.p) { if (cudaStreamSynchronize(s) != cudaSuccess) return nullptr; cudaFree(b.p); }
        b.p = nullptr; b.cap = 0;
        if (cudaMalloc(&b.p, n * sizeof(float)) != cudaSuccess) { b.p = nullptr; return nullptr; }
        b.cap = n;
        if (fresh) *fresh = true;
    }
    return b.p;
}

const float* zeros(size_t n, cudaStream_t s) {
    bool fresh = false;
    float* z = reserve(kZeros, n, s, &fresh);
    if (z && fresh && cudaMemsetAsync(z, 0, n * sizeof(float), s) != cudaSuccess) return nullptr;
    return z;
}
}  // namespace gdn_bf16_detail

cudaError_t bf16_widen(const uint16_t* w, size_t n, int slot, const float** out, cudaStream_t s) {
    const float* one = gdn_bf16_detail::device_one();
    float* f = gdn_bf16_detail::reserve(slot, n, s);
    if (!one || !f) return cudaErrorMemoryAllocation;
    const cudaError_t e = bf16_gemv_fp32_mmvf(w, one, f, (long long)n, 1, s);
    if (e == cudaSuccess) *out = f;
    return e;
}

cudaError_t gdn_bf16_in_proj(const uint16_t* w, const float* x, float* y,
                               int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}

cudaError_t gdn_bf16_conv_step(const uint16_t* w, float* state, const float* x, float* out,
                                int C, int dc, cudaStream_t s) {
    if (!w || !state || !x || !out || C <= 0 || dc < 2) return cudaErrorInvalidValue;
    const float* wf = nullptr;
    const cudaError_t e = bf16_widen(w, (size_t)C * (size_t)dc, gdn_bf16_detail::kConvW, &wf, s);
    if (e != cudaSuccess) return e;
    return gdn_conv_step(state, x, wf, out, C, dc, s);
}

cudaError_t gdn_ssm_norm_bf16w(const float* o, const uint16_t* norm_w_bf16, float* y,
                                 int h_v, int S, float eps, cudaStream_t s) {
    if (!o || !norm_w_bf16 || !y || h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    const float* nf = nullptr;
    const cudaError_t e = bf16_widen(norm_w_bf16, (size_t)S, gdn_bf16_detail::kNormW, &nf, s);
    if (e != cudaSuccess) return e;
    return rms_norm_weighted(o, nf, y, h_v, S, eps, s);
}

cudaError_t gdn_bf16_out_proj(const uint16_t* w, const float* x, float* y,
                                int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}


cudaError_t gdn_bf16_layer_step(const GdnBf16LayerW& w, const GdnDims& d, const float* x, float* conv_state, float* ssm_state,
                                float* y, cudaStream_t s) {
    if (!w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b || !w.conv1d || !w.A_log || !w.dt_bias || !w.norm ||
        !w.out_proj || !x || !conv_state || !ssm_state || !y)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.h_k <= 0 || d.h_v <= 0 || d.h_v % d.h_k != 0 || d.S != 128 || d.d_conv < 2) return cudaErrorInvalidValue;
    const size_t S = (size_t)d.S, hk = (size_t)d.h_k, hv = (size_t)d.h_v, grp = hv / hk;
    const size_t nq = hk * S, nv = hv * S, C = 2 * nq + nv;            // qkv channels: q | k | v
    // workspace: qkv, conv out, z, a, b, gate, beta, q/k expanded to h_v heads, o, normed o, gated o
    const size_t n_ws = 2 * C + nv + 4 * hv + 2 * nv + 3 * nv;
    float* ws = gdn_bf16_detail::reserve(gdn_bf16_detail::kLayerWs, n_ws, s);
    if (!ws) return cudaErrorMemoryAllocation;
    float* qkv = ws;            float* cv = qkv + C;      float* z = cv + C;
    float* a = z + nv;          float* b = a + hv;        float* g = b + hv;      float* beta = g + hv;
    float* qx = beta + hv;      float* kx = qx + nv;      float* o = kx + nv;     float* on = o + nv;   float* og = on + nv;
    const long long H = d.hidden;
    cudaError_t e = bf16_gemv_fp32_mmvf(w.in_proj_qkv, x, qkv, (long long)C, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_z, x, z, (long long)nv, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_a, x, a, (long long)hv, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_b, x, b, (long long)hv, H, s);
    // causal depthwise conv1d + SiLU over every qkv channel
    const float* conv_w = nullptr;
    if (e == cudaSuccess) e = bf16_widen(w.conv1d, C * (size_t)d.d_conv, gdn_bf16_detail::kConvW, &conv_w, s);
    if (e == cudaSuccess) e = native_gdn_conv_silu(conv_state, qkv, conv_w, cv, (int)C, d.d_conv, s);
    // L2-normalise the h_k q heads and h_k k heads (contiguous rows of S), then q *= 1/sqrt(S)
    if (e == cudaSuccess) e = native_gdn_l2_norm(cv, (int)(2 * hk), (int)S, d.eps, s);
    if (e == cudaSuccess) e = scale_inplace(cv, 1.0f / sqrtf((float)S), (long long)nq, s);
    // g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    if (e == cudaSuccess) e = bf16_widen(w.A_log, hv, gdn_bf16_detail::kALog, &a_log, s);
    if (e == cudaSuccess) e = bf16_widen(w.dt_bias, hv, gdn_bf16_detail::kDtBias, &dt_bias, s);
    if (e == cudaSuccess) e = fused_gdn_ab(a, b, a_log, dt_bias, beta, g, (int)hv, s);
    // value head h reads q/k head h / grp: copy each q/k head into grp consecutive slots, then step with h_k = h_v
    // (the ported step pairs value head h with q/k head h % h_k, which for h_k = h_v is head h itself).
    for (size_t r = 0; e == cudaSuccess && r < grp; ++r) {
        e = cudaMemcpy2DAsync(qx + r * S, grp * S * sizeof(float), cv, S * sizeof(float), S * sizeof(float), hk,
                              cudaMemcpyDeviceToDevice, s);
        if (e == cudaSuccess)
            e = cudaMemcpy2DAsync(kx + r * S, grp * S * sizeof(float), cv + nq, S * sizeof(float), S * sizeof(float), hk,
                                  cudaMemcpyDeviceToDevice, s);
    }
    if (e == cudaSuccess) e = native_gdn_step(ssm_state, qx, kx, cv + 2 * nq, g, beta, o, d.S, d.h_v, d.h_v, s);
    // o = RMSNorm(o_h) * norm.weight * silu(z_h)
    const float* norm_w = nullptr;
    if (e == cudaSuccess) e = bf16_widen(w.norm, S, gdn_bf16_detail::kNormW, &norm_w, s);
    if (e == cudaSuccess) e = rms_norm_weighted(o, norm_w, on, (int)hv, (int)S, d.eps, s);
    if (e == cudaSuccess) e = swiglu_launch(z, on, og, (long long)nv, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.out_proj, og, y, H, (long long)nv, s);
    return e;
}

}  // namespace kg
}  // namespace baloon
