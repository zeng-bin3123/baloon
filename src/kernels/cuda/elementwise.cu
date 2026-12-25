// [unit u739c93b0c3] elementwise.cu — glue kernels: embedding gather, GDN gate, scale/add/silu,
// f16/bf16 conversion, weighted RMS norm, mapped-memory copies, and the doorbell protocol.
#include <cuda_runtime.h>
#include <cstdint>
#include <initializer_list>
#include <cstdio>
#include <cmath>

#include "baloon/f16_bits.hpp"

namespace baloon {
namespace kern {

static constexpr int THREADS = 256;

// ---- grid helper ----
inline int grid_for(int n) { return (n + THREADS - 1) / THREADS; }

// ---- sync helper ----
inline cudaError_t sync_if_needed(cudaStream_t s) {
    return (s == 0) ? cudaStreamSynchronize(s) : cudaSuccess;
}

// ---- check_launch ----
inline cudaError_t check_launch(const char* name) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "%s launch error: %s\n", name, cudaGetErrorString(e));
    return e;
}

// ---- softplus_dev ----
__device__ __forceinline__ float softplus_dev(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

// ---- silu ----
__global__ void silu_kernel(float* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = v / (1.0f + expf(-v)); }
}
inline cudaError_t silu_inplace(float* x, int64_t n, cudaStream_t s = 0) {
    if (n <= 0) return cudaSuccess;
    silu_kernel<<<grid_for((int)n), THREADS, 0, s>>>(x, n);
    return check_launch("silu");
}

// ---- scale ----
__global__ void scale_kernel(float* __restrict__ x, float s, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}
inline cudaError_t scale_inplace(float* x, float s, int64_t n, cudaStream_t st = 0) {
    if (n <= 0) return cudaSuccess;
    scale_kernel<<<grid_for((int)n), THREADS, 0, st>>>(x, s, n);
    return check_launch("scale");
}

// ---- add ----
__global__ void add_kernel(float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
inline cudaError_t add_inplace(float* a, const float* b, int64_t n, cudaStream_t s = 0) {
    if (n <= 0) return cudaSuccess;
    add_kernel<<<grid_for((int)n), THREADS, 0, s>>>(a, b, n);
    return check_launch("add");
}

// ---- embedding gather ----
__global__ void embedding_gather_kernel(const uint8_t* __restrict__ codes,
                                        const float* __restrict__ scale,
                                        const float* __restrict__ offset,
                                        float* __restrict__ out,
                                        int bits, int per_byte, int group, int64_t n, int bias) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int byte_idx = (int)(i / per_byte);
    int shift = (int)((i % per_byte) * bits);
    int code = (codes[byte_idx] >> shift) & ((1 << bits) - 1);
    int g = (int)(i / group);
    float s = scale[g];
    float o = offset ? offset[g] : 0.0f;
    // (code + bias) * scale, rounded, then + offset, rounded: two separate roundings, never one FMA. On ivcore10 the
    // device compiler contracted both the plain expression and __fadd_rn(__fmul_rn(..)) into an FMA (the parity
    // test saw 7423 values one rounding off); the product goes through a volatile local, which no contraction crosses.
    volatile float prod = ((float)code + (float)bias) * s;
    out[i] = prod + o;
}
inline cudaError_t embedding_gather(const uint8_t* codes, const float* scale, const float* offset,
                                    float* out, int bits, int group, int64_t n, int bias,
                                    cudaStream_t s = 0) {
    int per_byte = 8 / bits;
    embedding_gather_kernel<<<grid_for((int)n), THREADS, 0, s>>>(
        codes, scale, offset, out, bits, per_byte, group, n, bias);
    return check_launch("embedding_gather");
}

// ---- GDN gate: gate[i] = softplus(alpha[i] + dt[i%hv]) * ssm_a[i%hv] ----
__global__ void gdn_gate_kernel(const float* __restrict__ alpha,
                                const float* __restrict__ dt,
                                const float* __restrict__ ssm_a,
                                float* __restrict__ gate, int hv, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int h = (int)(i % hv);
        gate[i] = softplus_dev(alpha[i] + dt[h]) * ssm_a[h];
    }
}
inline cudaError_t gdn_gate(const float* alpha, const float* dt, const float* ssm_a,
                            float* gate, int hv, int64_t n, cudaStream_t s = 0) {
    if (n <= 0 || hv <= 0 || !alpha || !dt || !ssm_a || !gate) return cudaErrorInvalidValue;
    {   // input and output buffers differ: the gate may not overlap alpha, dt or ssm_a
        const uintptr_t G = (uintptr_t)gate, B = (uintptr_t)n * sizeof(float), H = (uintptr_t)hv * sizeof(float);
        if ((uintptr_t)alpha < G + B && G < (uintptr_t)alpha + B) return cudaErrorInvalidValue;
        for (const float* in : {dt, ssm_a}) if ((uintptr_t)in < G + B && G < (uintptr_t)in + H) return cudaErrorInvalidValue;
    }
    gdn_gate_kernel<<<grid_for((int)n), THREADS, 0, s>>>(alpha, dt, ssm_a, gate, hv, n);
    return check_launch("gdn_gate");
}

// ---- RMS norm: 4 warps per block, row = block*4 + warp ----
__global__ void rms_norm_weighted_kernel(const float* __restrict__ x,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         int rows, int cols, float eps) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;  // REQUIRED guard
    const float* xr = x + (int64_t)row * cols;
    float* or_ = out + (int64_t)row * cols;
    float ss = 0.0f;
    for (int c = lane; c < cols; c += 32) ss += xr[c] * xr[c];
    // warp reduction
    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFF, ss, m);
    float scale = rsqrtf(ss / (float)cols + eps);
    for (int c = lane; c < cols; c += 32) or_[c] = xr[c] * scale * (gamma ? gamma[c] : 1.f);   // null weight = 1
}
inline cudaError_t rms_norm_weighted(const float* x, const float* gamma, float* out,
                                     int rows, int cols, float eps, cudaStream_t s = 0) {
    int blocks = (rows + 3) / 4;
    rms_norm_weighted_kernel<<<blocks, 128, 0, s>>>(x, gamma, out, rows, cols, eps);
    return check_launch("rms_norm_weighted");
}

// ---- f32 -> bf16 ----
__global__ void to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t bits;
        memcpy(&bits, &in[i], 4);
        out[i] = (uint16_t)((bits + ((bits >> 16) & 1) + 0x7FFF) >> 16);
    }
}
inline cudaError_t f32_to_bf16_bulk(const float* in, uint16_t* out, int64_t n, cudaStream_t s = 0) {
    if (n <= 0) return cudaSuccess;
    to_bf16_kernel<<<grid_for((int)n), THREADS, 0, s>>>(in, out, n);
    return check_launch("f32_to_bf16");
}

// ---- f32 -> f16 ----
__global__ void to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // The conversion shared with the host (f16_bits.hpp): round to nearest, ties to even, subnormals rounded,
    // finite overflow to inf, NaN kept NaN. (The previous body truncated the mantissa and flushed subnormals.)
    if (i < n) out[i] = baloon::f16bits::f16_from_f32(in[i]);
}
inline cudaError_t f32_to_f16_bulk(const float* in, uint16_t* out, int64_t n, cudaStream_t s = 0) {
    if (n <= 0) return cudaSuccess;
    to_f16_kernel<<<grid_for((int)n), THREADS, 0, s>>>(in, out, n);
    return check_launch("f32_to_f16");
}

// ---- copy_from_mapped (requires n%4==0, 16-byte aligned) ----
__global__ void copy_from_mapped_kernel(const float4* __restrict__ src, float4* __restrict__ dst, int n4) {
    int grid_size = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += grid_size)
        dst[i] = src[i];
}
inline cudaError_t copy_from_mapped(const float* src, float* dst, int n, cudaStream_t s = 0) {
    int n4 = n / 4;
    int bl = (n4 + THREADS - 1) / THREADS;
    if (bl > 64) bl = 64;
    copy_from_mapped_kernel<<<bl, THREADS, 0, s>>>((const float4*)src, (float4*)dst, n4);
    return check_launch("copy_from_mapped");
}

// ---- copy_i32_from_mapped ----
__global__ void copy_i32_from_mapped_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
    int grid_size = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += grid_size)
        dst[i] = src[i];
}
inline cudaError_t copy_i32_from_mapped(const int32_t* src, int32_t* dst, int n, cudaStream_t s = 0) {
    int bl = (n + THREADS - 1) / THREADS;
    if (bl > 64) bl = 64;
    copy_i32_from_mapped_kernel<<<bl, THREADS, 0, s>>>(src, dst, n);
    return check_launch("copy_i32_from_mapped");
}

// ---- doorbell ring (increment device counter in-memory) ----
__global__ void doorbell_ring_kernel(uint32_t* __restrict__ seq) {
    __threadfence();
    *seq = *seq + 1;
    __threadfence();
}
inline cudaError_t doorbell_ring(uint32_t* seq, cudaStream_t s = 0) {
    doorbell_ring_kernel<<<1, 1, 0, s>>>(seq);
    return check_launch("doorbell_ring");
}

// ---- doorbell wait ----
__global__ void doorbell_wait_kernel(const volatile uint32_t* __restrict__ flag, uint32_t seq) {
    while (*flag != seq) {}
}
inline cudaError_t doorbell_wait(const uint32_t* flag, uint32_t seq, cudaStream_t s = 0) {
    doorbell_wait_kernel<<<1, 1, 0, s>>>(flag, seq);
    return check_launch("doorbell_wait");
}

// ---- doorbell publish ----
__global__ void doorbell_publish_kernel(uint32_t* __restrict__ flag, uint32_t value) {
    __threadfence();
    *flag = value;
}
inline cudaError_t doorbell_publish(uint32_t* flag, uint32_t value, cudaStream_t s = 0) {
    doorbell_publish_kernel<<<1, 1, 0, s>>>(flag, value);
    return check_launch("doorbell_publish");
}

}  // namespace kern
}  // namespace baloon
