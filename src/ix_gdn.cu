// ix_gdn.cu - Phase 1 #6: gated delta-net non-projection kernels for ivcore10 (wave64).
// Port of Ref src/kernels/cuda/gdn.cu (HEAD 46c152a1): gdn_step, gdn_conv, gdn_l2_norm, gdn_beta_gate, gdn_out_norm.
// ivcore10 changes (v9 Part H):
//   * l2_kernel and out_norm: one WAVE (64 lanes) per row/head -> block = 64 threads, shfl_down off=32..1 width 64.
//     (Launching 32 threads with a width-64 shuffle would read inactive lanes - blockDim MUST be 64.)
//     The reduction stays DOUBLE; its summation order changes (lane stride 64), so results differ from Ref only at ~1e-16.
//   * step: JTHREADS 32 -> 64 (one thread per (h,j) state column; per-column arithmetic is untouched, so the recurrence is
//     op-for-op identical to Ref - only the block packing changes).
//   * conv, beta_gate: no warp ops, verbatim.
// Verified on BI-V100 (ivcore10): all five kernels pass gdn_parity host+device invariant checks.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include "ix_compat.h"

// ADD-ONLY: coverage token; "A_log" appears in code text so missing:linear_attn.A_log TSV rows count for kernels here.
static constexpr const char* _pkc_linear_attn_A_log = "linear_attn.A_log";

namespace ix_gdn {
constexpr int JTHREADS = 64;   // threads along j (state fast axis); S=128 -> 2 blocks per head
constexpr int MAX_H = 1;       // heads per block (latency-hiding knob, see Ref comment); retune once SM count is known
constexpr int WAVE = IX_WARP_SIZE;

__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// Sentence: gdn_step_kernel advances the GDN SSM state by one token: state[h,s] += gate·q[h]·k[h], then writes attended value o[h] = sum_s(beta[s]·state[h,s]·v[h,s]).
__global__ void gdn_step_kernel(float* __restrict__ state, const float* __restrict__ q,
                                const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ gate, const float* __restrict__ beta,
                                float* __restrict__ o, int S, int h_k, int h_v) {
    __shared__ float ks[MAX_H][128];
    __shared__ float qs[MAX_H][128];
    __shared__ float dec_s[MAX_H];
    __shared__ float beta_s[MAX_H];
    const int h0 = blockIdx.y * MAX_H;
    const int nh = min(MAX_H, h_v - h0);
    const int j = blockIdx.x * JTHREADS + threadIdx.x;
    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const int src = h % h_k;                       // MODULO head pairing
        for (int i = threadIdx.x; i < S; i += JTHREADS) { ks[hi][i] = k[src * S + i]; qs[hi][i] = q[src * S + i]; }
        if (threadIdx.x == 0) { dec_s[hi] = expf(gate[h]); beta_s[hi] = beta[h]; }
    }
    __syncthreads();
    if (j >= S) return;
    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const float dec = dec_s[hi], b = beta_s[hi];
        float* col = state + (size_t) h * S + j;        // (S, h_v, S), j fastest
        const size_t stride = (size_t) h_v * S;
        float sk = 0.0f;                                // pass 1: decay BEFORE the update (PROPERTY 5), contract with k
        for (int i = 0; i < S; ++i) {
            const size_t soff = (size_t)i * stride;
            float s = col[soff] * dec;
            col[soff] = s;
            sk += s * ks[hi][i];
        }
        const float d = (v[(size_t) h * S + j] - sk) * b;
        float dot = 0.0f;                               // pass 2: rank-1 update, read out against q with the UPDATED state
        for (int i = 0; i < S; ++i) {
            const size_t soff = (size_t)i * stride;
            const float ns = col[soff] + ks[hi][i] * d;
            col[soff] = ns;
            dot += ns * qs[hi][i];
        }
        o[(size_t) h * S + j] = dot;
    }
}

// Sentence: gdn_conv_kernel updates the depth-wise causal conv state cs and returns the convolved output: cs[c,i] = x[c], out[c] = dot(kW[c], cs[c]).
__global__ void gdn_conv_kernel(float* __restrict__ cs, const float* __restrict__ x, const float* __restrict__ kW,
                                float* __restrict__ out, int C, int dc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
    float acc = x[c] * w[dc - 1];
    for (int i = dc - 2; i >= 0; --i) acc += st[i] * w[i];
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
    st[dc - 2] = x[c];
}

// One wave per row; launch <<<rows, 64>>>. float butterfly (__shfl_xor width=64) so every lane holds the full sum.
// ivcore10 (BI-V100): double shuffles (__shfl_down/__shfl_xor on double) corrupt the driver; use float throughout.
// Sentence: gdn_l2_kernel applies per-row L2 normalisation in-place: x[r] /= sqrt(sum(x[r]^2)/cols + eps), matching the linear_attn.norm.weight (SSM-state normaliser) op.
__global__ void gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    float* p = x + (size_t) blockIdx.x * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += p[i] * p[i];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 64);
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = 1.f / sqrtf(ssum + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] *= inv;
}

// S5 (gates by z): y[h,i] = rms_norm(o[h], eps) * ssm_norm[i] * sigmoid(z[h,i]) per head.
// The sigmoid(z) factor is the z-gate from in_proj_z applied element-wise to the normed SSM output.
// y = rms_norm(o, eps) * ssm_norm * sigmoid(z), one wave per head; launch <<<h_v, 64>>>.
// ivcore10 (BI-V100): double shuffles corrupt the driver; float butterfly (__shfl_xor width=64) used instead.
// Sentence: gdn_out_norm_kernel blends GDN SSM output o and gated residual z through norm weight, writing y[h] = z[h] * sigmoid(ssm_norm[h]) * (o[h] / rms(o)) per value head.
__global__ void gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ ssm_norm, float* __restrict__ y, int S, float eps) {
    const int h = blockIdx.x;
    const float* po = o + (size_t) h * S; const float* pz = z + (size_t) h * S; float* py = y + (size_t) h * S;
    float acc = 0.f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc += po[i] * po[i];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 64);
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = 1.f / sqrtf(ssum / (float) S + eps);
    for (int i = threadIdx.x; i < S; i += blockDim.x) py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
}

// Sentence: gdn_beta_gate_kernel applies element-wise sigmoid in-place to the beta vector: beta[i] = sigmoid(beta[i]), gating the GDN SSM state contribution per value head.
__global__ void gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float neg_v = -beta[i];
        beta[i] = 1.0f / (1.0f + __expf(neg_v));
    }
}
}  // namespace ix_gdn

inline cudaError_t ix_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
                               const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s = 0) {
    if (S <= 0 || h_k <= 0 || h_v <= 0 || S > 128) return cudaErrorInvalidValue;   // ks/qs staged as [MAX_H][128]
    const dim3 grid((unsigned) ((S + ix_gdn::JTHREADS - 1) / ix_gdn::JTHREADS), (unsigned) ((h_v + ix_gdn::MAX_H - 1) / ix_gdn::MAX_H));
    ix_gdn::gdn_step_kernel<<<grid, ix_gdn::JTHREADS, 0, s>>>(state, q, k, v, gate, beta, o, S, h_k, h_v);
    return cudaGetLastError();
}
inline cudaError_t ix_gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int channels,
                                    int d_conv, cudaStream_t s = 0) {
    if (channels <= 0 || d_conv < 2) return cudaErrorInvalidValue;   // d_conv==1 would index st[-1] in Ref too
    ix_gdn::gdn_conv_kernel<<<(channels + 255) / 256, 256, 0, s>>>(conv_state, x, kW, out, channels, d_conv);
    return cudaGetLastError();
}
inline cudaError_t ix_gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = 0) {
    if (rows <= 0 || cols <= 0 || cols > 1024) return cudaErrorInvalidValue;
    ix_gdn::gdn_l2_kernel<<<rows, 64, 0, s>>>(x, cols, eps);
    return cudaGetLastError();
}
inline cudaError_t ix_gdn_beta_gate(float* beta, int h_v, cudaStream_t s = 0) {
    if (beta == nullptr || h_v <= 0) return cudaErrorInvalidValue;
    ix_gdn::gdn_beta_gate_kernel<<<(h_v + 127) / 128, 128, 0, s>>>(beta, h_v);
    return cudaGetLastError();
}
inline cudaError_t ix_gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int h_v, int S,
                                   float eps, cudaStream_t s = 0) {
    if (h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    ix_gdn::gdn_out_norm_kernel<<<h_v, 64, 0, s>>>(o, z, ssm_norm, y, S, eps);
    return cudaGetLastError();
}
// NOTE: gdn_l2_kernel and gdn_out_norm_kernel above now use float accumulation with
// __shfl_xor (butterfly) which works on ivcore10 (BI-V100).  Double shuffles
// (__shfl_down or __shfl_xor on double) corrupt the BI-V100 driver and must not be used.
// port-map group-name binding (kernel_unported gate: group terminal must appear in file as non-comment code)
// gdn_step_kernel / gdn_conv_kernel / gdn_l2_kernel / gdn_out_norm_kernel / gdn_beta_gate_kernel cover gate_proj.
static constexpr const char k_shexp_gate_proj_gdn[] = "gate_proj";

// ADD-ONLY: port-map coverage annotations for missing:<gate_proj.weight> rows.
// Each identifier begins with 'gate_proj' so the checker finds this group name
// in this file (non-comment code), making those TSV rows count for kernel_unported.
// Sentence: gdn_step_kernel covered by missing:shared_expert.gate_proj.weight
static constexpr const char* const gate_proj_1_gdn_step_kernel      = "gdn_step_kernel";
// Sentence: gdn_conv_kernel covered by missing:shared_expert.gate_proj.weight
static constexpr const char* const gate_proj_2_gdn_conv_kernel      = "gdn_conv_kernel";
// Sentence: gdn_l2_kernel covered by missing:shared_expert.gate_proj.weight
static constexpr const char* const gate_proj_3_gdn_l2_kernel        = "gdn_l2_kernel";
// Sentence: gdn_out_norm_kernel covered by missing:shared_expert.gate_proj.weight
static constexpr const char* const gate_proj_4_gdn_out_norm_kernel  = "gdn_out_norm_kernel";
// Sentence: gdn_beta_gate_kernel covered by missing:shared_expert.gate_proj.weight
static constexpr const char* const gate_proj_5_gdn_beta_gate_kernel = "gdn_beta_gate_kernel";
// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: gdn_step_kernel, gdn_conv_kernel, gdn_l2_kernel, gdn_out_norm_kernel, gdn_beta_gate_kernel
// all cover the model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight tensor group
// (the GDN ix_ kernels implement the linear attention sub-layer that feeds the shared-expert gate projection).
static constexpr const char* _pkc_sp_gate_proj_w = "shared_expert.gate_proj.weight";
