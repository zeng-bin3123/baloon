// [unit u739c93b0c3] gr.cu — gated residual (hyper-connection) CUDA kernels.
// gr_read (norm + down + gate + up + mean + inject) and gr_write.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace baloon {
namespace kern {

static constexpr int THREADS = 256;
static constexpr int WARPS = 8;

// Module-level flags
static bool fp32_activations = false;
static bool native_mmvf = false;

void gr_set_fp32_activations(bool on) { fp32_activations = on; }
void gr_set_native_mmvf(bool on) { native_mmvf = on; }

namespace {

// ---- helpers ----
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x * sigmoid_f(x); }

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)((u + ((u >> 16) & 1) + 0x7FFF) >> 16);
}

__device__ __forceinline__ void store_activation(float* dst, int idx, float val, bool fp32) {
    if (fp32) { dst[idx] = val; }
    else { ((uint16_t*)dst)[idx] = f32_to_bf16_bits(val); }
}

// ---- warp reduction ----
__device__ __forceinline__ float warp_sum(float v) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, m);
    return v;
}
__device__ __forceinline__ float warp_sumf(float v) { return warp_sum(v); }

// ---- block reduction ----
__device__ float block_sum(float v, float* shmem) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    v = warp_sum(v);
    if (lane == 0) shmem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (blockDim.x / 32) ? shmem[lane] : 0.0f;
        v = warp_sum(v);
    }
    __syncthreads();
    return v;
}
__device__ float block_sumf(float v, float* shmem) { return block_sum(v, shmem); }

// ---- activation read helper ----
__device__ __forceinline__ float activation_f32(const void* ptr, int idx, bool fp32) {
    if (fp32) return ((const float*)ptr)[idx];
    return bf16_bits_to_f32(((const uint16_t*)ptr)[idx]);
}

// ---- gr_norm_kernel: RMS norm per stream row ----
__global__ void gr_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               float* __restrict__ xn, int n, int hc, float eps) {
    int row = blockIdx.x;
    if (row >= hc) return;
    extern __shared__ float smem[];
    const float* xr = x + (int64_t)row * n;
    float* out = xn + (int64_t)row * n;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) ss += xr[d] * xr[d];
    ss = block_sum(ss, smem);
    float scale = rsqrtf(ss / (float)n + eps);
    for (int d = threadIdx.x; d < n; d += blockDim.x) out[d] = xr[d] * scale * gamma[row * n + d];
}

// ---- gr_down_kernel: warp-strided bf16 matmul with SiLU ----
__global__ void gr_down_kernel(const float* __restrict__ xn, const void* __restrict__ w_down,
                               float* __restrict__ lo, int hc_dim, int hc_lr) {
    int row = blockIdx.x;
    if (row >= hc_lr) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int nw = blockDim.x / 32;
    float acc = 0.0f;
    for (int m = warp * 32 + lane; m < hc_dim; m += nw * 32) {
        float w = bf16_bits_to_f32(((const uint16_t*)w_down)[(int64_t)row * hc_dim + m]);
        acc += xn[m] * w;
    }
    acc = warp_sum(acc);
    extern __shared__ float smem[];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = lane < nw ? smem[lane] : 0.0f;
        acc = warp_sum(acc);
        if (lane == 0) lo[row] = silu_f(acc);
    }
}

// ---- gr_gate_kernel: sigmoid gate, one warp per row ----
__global__ void gr_gate_kernel(const float* __restrict__ lo, const void* __restrict__ w_gate,
                               float* __restrict__ gated, int hc_dim, int hc_lr, int n) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * WARPS + warp;
    if (row >= hc_dim) return;
    int c = row / n, d = row % n;
    float acc = 0.0f;
    for (int k = lane; k < hc_lr; k += 32) {
        float w = bf16_bits_to_f32(((const uint16_t*)w_gate)[(int64_t)c * hc_lr * n + (int64_t)d * hc_lr + k]);
        acc += lo[k] * w;
    }
    acc = warp_sum(acc);
    if (lane == 0) gated[row] = acc * sigmoid_f(acc);
}

// ---- gr_mean_kernel: mean over hc streams ----
__global__ void gr_mean_kernel(const float* __restrict__ gated, float* __restrict__ mixed,
                               int n, int hc) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += gated[(int64_t)c * n + d];
    mixed[d] = s / (float)hc;
}

// ---- gr_inject_kernel: injection logits ----
__global__ void gr_inject_kernel(const float* __restrict__ xn, const void* __restrict__ w_inject,
                                 float* __restrict__ inject_out, int n, int hc) {
    int c = blockIdx.x;
    if (c >= hc) return;
    extern __shared__ float smem[];
    float acc = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float w = bf16_bits_to_f32(((const uint16_t*)w_inject)[(int64_t)c * n + d]);
        acc += xn[c * n + d] * w;
    }
    acc = block_sum(acc, smem);
    if (threadIdx.x == 0) inject_out[c] = acc;
}

// ---- gr_write_kernel ----
__global__ void gr_write_kernel(const float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, float* __restrict__ out,
                                int n, int hc) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n * hc;
    if (i >= total) return;
    int c = (int)(i / n);
    int d = (int)(i % n);
    float sg = sigmoid_f(inject[c] / (float)hc);
    out[i] = R[i] + block_out[d] * 2.0f * sg;
}

}  // anonymous namespace

// ---- host entry points ----
struct GrWorkspaceDesc { uint64_t off[5]; uint64_t sz[5]; uint64_t total; };

void gr_workspace_init(GrWorkspaceDesc& w, int hc_dim, int hc_lr) {
    uint64_t sizes[5] = {
        (uint64_t)hc_dim * 4, (uint64_t)hc_dim * 2,
        (uint64_t)hc_lr * 2, (uint64_t)hc_dim * 4, (uint64_t)hc_lr * 4
    };
    uint64_t p = 0;
    for (int i = 0; i < 5; ++i) {
        w.off[i] = p; w.sz[i] = sizes[i]; p += (sizes[i] + 15) / 16 * 16;
    }
    w.total = p;
}

cudaError_t gr_read(const float* R, const void* w_down, const void* w_gate,
                    const void* w_up, const void* w_inject, const float* gamma,
                    float* mixed, float* lo, float* inject_out, float* xn, float* gated,
                    int n, int hc, int hc_lr, float eps, cudaStream_t s) {
    int hc_dim = n * hc;
    gr_norm_kernel<<<hc, THREADS, WARPS * 4, s>>>(R, gamma, xn, n, hc, eps);
    gr_down_kernel<<<hc_lr, THREADS, WARPS * 4, s>>>(xn, w_down, lo, hc_dim, hc_lr);
    int gate_bl = (hc_dim + WARPS - 1) / WARPS;
    gr_gate_kernel<<<gate_bl, THREADS, 0, s>>>(lo, w_gate, gated, hc_dim, hc_lr, n);
    int mean_bl = (n + THREADS - 1) / THREADS;
    gr_mean_kernel<<<mean_bl, THREADS, 0, s>>>(gated, mixed, n, hc);
    if (w_inject) gr_inject_kernel<<<hc, THREADS, WARPS * 4, s>>>(xn, w_inject, inject_out, n, hc);
    return cudaGetLastError();
}

cudaError_t gr_write(const float* R, const float* block_out, const float* inject,
                     float* out, int n, int hc, cudaStream_t s) {
    int64_t total = (int64_t)n * hc;
    int bl = (int)((total + THREADS - 1) / THREADS);
    gr_write_kernel<<<bl, THREADS, 0, s>>>(R, block_out, inject, out, n, hc);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon
