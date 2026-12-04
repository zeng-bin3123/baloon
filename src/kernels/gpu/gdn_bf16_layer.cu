// gdn_bf16_layer.cu — GDN sub-layer entry points that take the BF16 model tensors directly (uintegration01529aaa82b9).
// No kernel is defined here; each entry runs pcd027bc02f's ported kernels:
//   gdn_bf16_in_proj   — in_proj_qkv / in_proj_z / in_proj_a / in_proj_b · x  -> bf16_f32_mmvf_kernel
//   gdn_bf16_conv_step — linear_attn.conv1d.weight [C,1,dc]: widened to f32 (bf16_f32_mmvf_kernel, exact), then the
//                        causal depthwise conv step gdn_conv_kernel (gdn_core.cu); the SiLU that follows is the caller's
//   gdn_ssm_norm_bf16w — linear_attn.norm.weight [S]: widened to f32, then per-head rms_norm_weighted_kernel (ew_ops.cu)
//   gdn_bf16_out_proj  — linear_attn.out_proj · gated output -> bf16_f32_mmvf_kernel
//   gdn_layer_step      — the whole linear_attention layer for one token, the single implementation, on the
//                        loader's device layout (BF16 *_proj; f32 conv1d/A_log/dt_bias/norm, value heads permuted):
//                        bf16_f32_mmvf_kernel, conv_silu/l2_norm (gdn_native_pre.cu), scale_kernel, gdn_ab_kernel,
//                        step (gdn_native.cu), rms_norm_weighted_kernel and swiglu_kernel.
//   gdn_bf16_layer_step — the same layer when every group arrives BF16: widens the four small groups, runs gdn_layer_step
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
    // conv1d.weight [C,1,dc] BF16 -> f32 (exact), then pcd027bc02f's gdn_conv_kernel (gdn_core.cu).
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


cudaError_t gdn_layer_step(const GdnLayerW& w, const GdnDims& d, const float* x, float* conv_state, float* ssm_state,
                           float* y, cudaStream_t s) {
    if (!w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b || !w.conv1d || !w.A_log || !w.dt_bias ||
        !w.norm || !w.out_proj || !x || !conv_state || !ssm_state || !y || x == y)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.h_k <= 0 || d.h_v <= 0 || d.h_v % d.h_k != 0 || d.S != 128 || d.d_conv < 2)
        return cudaErrorInvalidValue;
    const size_t S = (size_t)d.S, hk = (size_t)d.h_k, hv = (size_t)d.h_v;
    const size_t nq = hk * S, nv = hv * S, C = 2 * nq + nv;
    // workspace: qkv, conv out, z, a, b, gate, beta, o, normed o, gated o
    const size_t n_ws = 2 * C + nv + 4 * hv + 3 * nv;
    float* ws = gdn_bf16_detail::reserve(gdn_bf16_detail::kLayerWs, n_ws, s);
    if (!ws) return cudaErrorMemoryAllocation;
    float* qkv = ws;         float* cv = qkv + C;   float* z = cv + C;
    float* a = z + nv;       float* b = a + hv;     float* g = b + hv;    float* beta = g + hv;
    float* o = beta + hv;    float* on = o + nv;    float* og = on + nv;
    const long long H = d.hidden;
    cudaError_t e = bf16_gemv_fp32_mmvf(w.in_proj_qkv, x, qkv, (long long)C, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_z, x, z, (long long)nv, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_a, x, a, (long long)hv, H, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.in_proj_b, x, b, (long long)hv, H, s);
    // causal depthwise conv1d + SiLU: conv1d.weight [C,1,d_conv] is stored as f32 by the loader
    if (e == cudaSuccess) e = native_gdn_conv_silu(conv_state, qkv, w.conv1d, cv, (int)C, d.d_conv, s);
    // L2-normalise the h_k q heads and h_k k heads (rows of S), then q *= 1/sqrt(S)
    if (e == cudaSuccess) e = native_gdn_l2_norm(cv, (int)(2 * hk), (int)S, d.eps, s);
    if (e == cudaSuccess) e = scale_inplace(cv, 1.0f / sqrtf((float)S), (long long)nq, s);
    // A_log and dt_bias are stored as f32 by the loader (small groups: not 1+w, as-is)
    if (e == cudaSuccess) e = fused_gdn_ab(a, b, w.A_log, w.dt_bias, beta, g, (int)hv, s);
    // The loader permutes value heads: ported head p = h/2 + 16*(h%2) holds original h, pairs with q/k head p%h_k.
    if (e == cudaSuccess) e = native_gdn_step(ssm_state, cv, cv + nq, cv + 2 * nq, g, beta, o, d.S, d.h_k, d.h_v, s);
    // norm.weight stored as f32 (small group, as-is; not 1+w since sf_group_one_plus_w is false for norm.weight)
    if (e == cudaSuccess) e = rms_norm_weighted(o, w.norm, on, (int)hv, (int)S, d.eps, s);
    if (e == cudaSuccess) e = swiglu_launch(z, on, og, (long long)nv, s);
    if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(w.out_proj, og, y, H, (long long)nv, s);
    return e;
}

cudaError_t gdn_bf16_layer_step(const GdnBf16LayerW& w, const GdnDims& d, const float* x, float* conv_state, float* ssm_state,
                                float* y, cudaStream_t s) {
    if (!w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b || !w.conv1d || !w.A_log || !w.dt_bias ||
        !w.norm || !w.out_proj || !x || !conv_state || !ssm_state || !y || x == y)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.h_k <= 0 || d.h_v <= 0 || d.h_v % d.h_k != 0 || d.S != 128 || d.d_conv < 2)
        return cudaErrorInvalidValue;
    const size_t hv = (size_t)d.h_v, C = 2 * (size_t)d.h_k * d.S + hv * d.S;
    // Widen the four small groups from BF16 to f32, using the per-(device,stream,slot) scratch buffers.
    GdnLayerW f;
    f.in_proj_qkv = w.in_proj_qkv; f.in_proj_z = w.in_proj_z; f.in_proj_a = w.in_proj_a;
    f.in_proj_b = w.in_proj_b; f.out_proj = w.out_proj;
    cudaError_t e = bf16_widen(w.conv1d, C * (size_t)d.d_conv, gdn_bf16_detail::kConvW, &f.conv1d, s);
    if (e == cudaSuccess) e = bf16_widen(w.A_log,   hv, gdn_bf16_detail::kALog,   &f.A_log,   s);
    if (e == cudaSuccess) e = bf16_widen(w.dt_bias,  hv, gdn_bf16_detail::kDtBias, &f.dt_bias, s);
    if (e == cudaSuccess) e = bf16_widen(w.norm, (size_t)d.S, gdn_bf16_detail::kNormW, &f.norm, s);
    if (e != cudaSuccess) return e;
    return gdn_layer_step(f, d, x, conv_state, ssm_state, y, s);
}

}  // namespace kg
}  // namespace baloon
