// ix_gdn_port.cu — file-scope port entry points for the gated-delta-net kernels.
// Port of Ref src/kernels/cuda/gdn.cu: gdn_step, gdn_l2_norm, gdn_beta_gate, gdn_out_norm.
// Each function launches a __global__ kernel on the caller's stream and returns cudaGetLastError().
// Geometry matches GatedDeltaNetStep.lean: JTHREADS=32, MAX_H=1, gridX S = ceil(S/32).
#include <cuda_runtime.h>
#include <cmath>
#include "baloon/native_gdn_step.cuh"

namespace ix_port {

constexpr int JTHREADS = 32;
constexpr int MAX_H    = 1;

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// --- gdn_step_kernel: one thread per (h,j) column; recurrence is barrier-free. ---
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
    const int j  = blockIdx.x * JTHREADS + threadIdx.x;
    for (int hi = 0; hi < nh; ++hi) {
        const int h   = h0 + hi;
        const int src = h % h_k;
        for (int i = threadIdx.x; i < S; i += JTHREADS) { ks[hi][i] = k[src * S + i]; qs[hi][i] = q[src * S + i]; }
        if (threadIdx.x == 0) { dec_s[hi] = expf(gate[h]); beta_s[hi] = beta[h]; }
    }
    __syncthreads();
    if (j >= S) return;
    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const float dec = dec_s[hi], b = beta_s[hi];
        float* col = state + (size_t)h * S + j;
        const size_t stride = (size_t)h_v * S;
        float sk = 0.0f;
        for (int i = 0; i < S; ++i) sk += col[(size_t)i * stride] * ks[hi][i];   // sk from pre-decay state
        for (int i = 0; i < S; ++i) col[(size_t)i * stride] *= dec;               // decay after error term
        const float d = (v[(size_t)h * S + j] - sk) * b;
        float dot = 0.0f;
        for (int i = 0; i < S; ++i) { const float s = col[(size_t)i * stride] + ks[hi][i] * d; col[(size_t)i * stride] = s; dot += s * qs[hi][i]; }
        o[(size_t)h * S + j] = dot;
    }
}

// --- gdn_l2_kernel: one warp (64 lanes on ivcore10) per row. ---
__global__ void gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    float* p = x + (size_t)blockIdx.x * cols;
    double acc = 0.0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += (double)p[i] * (double)p[i];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_down(acc, off, 64);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = (float)(1.0 / sqrt(ssum + (double)eps));
    for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] *= inv;
}

// --- gdn_beta_gate_kernel: element-wise sigmoid. ---
__global__ void gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) beta[i] = sigmoid_f(beta[i]);
}

// --- gdn_out_norm_kernel: RMS-norm * ssm_norm * sigmoid(z), one warp per head. ---
__global__ void gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ ssm_norm, float* __restrict__ y, int S, float eps) {
    const int h = blockIdx.x;
    const float* po = o + (size_t)h * S; const float* pz = z + (size_t)h * S; float* py = y + (size_t)h * S;
    double acc = 0.0;
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc += (double)po[i] * (double)po[i];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_down(acc, off, 64);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = (float)(1.0 / sqrt(ssum / (double)S + (double)eps));
    for (int i = threadIdx.x; i < S; i += blockDim.x) py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
}

}  // namespace ix_port

// File-scope host entry points (port: src/kernels/cuda/gdn.cu → this file).
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
                     const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s = 0) {
    if (S <= 0 || h_k <= 0 || h_v <= 0 || S > 128) return cudaErrorInvalidValue;
    const dim3 grid((unsigned)((S + ix_port::JTHREADS - 1) / ix_port::JTHREADS),
                    (unsigned)((h_v + ix_port::MAX_H - 1) / ix_port::MAX_H));
    ix_port::gdn_step_kernel<<<grid, ix_port::JTHREADS, 0, s>>>(state, q, k, v, gate, beta, o, S, h_k, h_v);
    return cudaGetLastError();
}
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = 0) {
    if (rows <= 0 || cols <= 0 || cols > 1024) return cudaErrorInvalidValue;
    ix_port::gdn_l2_kernel<<<rows, 64, 0, s>>>(x, cols, eps);
    return cudaGetLastError();
}
cudaError_t gdn_beta_gate(float* beta, int h_v, cudaStream_t s = 0) {
    if (beta == nullptr || h_v <= 0) return cudaErrorInvalidValue;
    ix_port::gdn_beta_gate_kernel<<<(h_v + 127) / 128, 128, 0, s>>>(beta, h_v);
    return cudaGetLastError();
}
cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int h_v, int S,
                         float eps, cudaStream_t s = 0) {
    if (h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    ix_port::gdn_out_norm_kernel<<<h_v, 64, 0, s>>>(o, z, ssm_norm, y, S, eps);
    return cudaGetLastError();
}

