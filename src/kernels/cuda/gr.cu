// [unit u739c93b0c3, u0f4c0b89be] gr.cu — gated residual (hyper-connection) CUDA kernels.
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
        if (lane == 0) shmem[0] = v;   // broadcast total: without this every thread returns its own partial
    }
    __syncthreads();
    return shmem[0];   // all threads read the same total (not just warp 0)
}
__device__ float block_sumf(float v, float* shmem) { return block_sum(v, shmem); }

// ---- activation read helper ----
__device__ __forceinline__ float activation_f32(const void* ptr, int idx, bool fp32) {
    if (fp32) return ((const float*)ptr)[idx];
    return bf16_bits_to_f32(((const uint16_t*)ptr)[idx]);
}

// ---- gr_norm_kernel: RMS norm, ONE block per stream (the reduction is per stream, a per-thread accumulator is not a sum).
// Writes the fp32 normalised row (xn) and, for the bf16 variant, its bf16 rounding (xq) that the down GEMV consumes.
__global__ void gr_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               float* __restrict__ xn, uint16_t* __restrict__ xq, int n, int hc, float eps) {
    int row = blockIdx.x;
    if (row >= hc) return;
    extern __shared__ float smem[];
    const float* xr = x + (int64_t)row * n;
    float* out = xn + (int64_t)row * n;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) ss += xr[d] * xr[d];
    ss = block_sum(ss, smem);
    float scale = rsqrtf(ss / (float)n + eps);
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        const float v = xr[d] * scale * gamma[row * n + d];
        out[d] = v;
        if (xq) store_activation(reinterpret_cast<float*>(xq), row * n + d, v, false);
    }
}

// ---- gr_down_kernel: one block per output row; its 8 warps split the hc*n_embd reduction.
// Warp w, lane l take i = 32w + l + 256m (every element once). w_down[k][i] is read at k*hc_dim + i (manifest layout).
// act is the fp32 xn (fp32 variant) or the bf16 xq (bf16 variant). native: weights and activations read as bf16 PAIRS
// (one 32-bit word per lane step) — the native MMVF variant, which needs an even hc_dim.
__global__ void gr_down_kernel(const void* __restrict__ act, bool act_fp32, bool native, const void* __restrict__ w_down,
                               float* __restrict__ lo, uint16_t* __restrict__ lq, int hc_dim, int hc_lr) {
    int row = blockIdx.x;
    if (row >= hc_lr) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int nw = blockDim.x / 32;
    const uint16_t* wr = (const uint16_t*)w_down + (int64_t)row * hc_dim;
    float acc = 0.0f;
    if (native) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wr);
        for (int m = warp * 32 + lane; m < hc_dim / 2; m += nw * 32) {
            const uint32_t pw = w2[m];
            acc += activation_f32(act, 2 * m, act_fp32) * bf16_bits_to_f32((uint16_t)(pw & 0xffffu)) +
                   activation_f32(act, 2 * m + 1, act_fp32) * bf16_bits_to_f32((uint16_t)(pw >> 16));
        }
    } else {
        for (int m = warp * 32 + lane; m < hc_dim; m += nw * 32) acc += activation_f32(act, m, act_fp32) * bf16_bits_to_f32(wr[m]);
    }
    acc = warp_sum(acc);
    extern __shared__ float smem[];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = lane < nw ? smem[lane] : 0.0f;
        acc = warp_sum(acc);
        if (lane == 0) {
            const float v = silu_f(acc);
            lo[row] = v;
            if (lq) store_activation(reinterpret_cast<float*>(lq), row, v, false);
        }
    }
}

// ---- gr_gate_kernel: one warp per output row (row = 8*block + warp), lanes striding hc_lr.
// w_up[i][k] is read at i*hc_lr + k without permutation. lo_act is the fp32 lo or its bf16 copy lq.
__global__ void gr_gate_kernel(const void* __restrict__ lo_act, bool act_fp32, bool native, const void* __restrict__ w_gate,
                               float* __restrict__ gated, int hc_dim, int hc_lr) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * WARPS + warp;
    if (row >= hc_dim) return;
    const uint16_t* wr = (const uint16_t*)w_gate + (int64_t)row * hc_lr;
    float acc = 0.0f;
    if (native) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wr);
        for (int k = lane; k < hc_lr / 2; k += 32) {
            const uint32_t pw = w2[k];
            acc += activation_f32(lo_act, 2 * k, act_fp32) * bf16_bits_to_f32((uint16_t)(pw & 0xffffu)) +
                   activation_f32(lo_act, 2 * k + 1, act_fp32) * bf16_bits_to_f32((uint16_t)(pw >> 16));
        }
    } else {
        for (int k = lane; k < hc_lr; k += 32) acc += activation_f32(lo_act, k, act_fp32) * bf16_bits_to_f32(wr[k]);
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

// ---- gr_inject_kernel: 32*hc threads, warp c = tid/32 is stream c (< hc): one warp per stream.
__global__ void gr_inject_kernel(const float* __restrict__ xn, const void* __restrict__ w_inject,
                                 float* __restrict__ inject_out, int n, int hc) {
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (c >= hc) return;
    const uint16_t* wr = (const uint16_t*)w_inject + (int64_t)c * n;
    const float* xr = xn + (int64_t)c * n;
    float acc = 0.0f;
    for (int d = lane; d < n; d += 32) acc += xr[d] * bf16_bits_to_f32(wr[d]);
    acc = warp_sum(acc);
    if (lane == 0) inject_out[c] = acc;
}

// ---- gr_write_kernel: out = R + block_out * 2σ(inject/hc). Every stream adds the SAME block output with its own
// weight; threads t < hc compute the weights into shared memory before the barrier; a grid-stride loop covers every
// i < hc*n_embd exactly once (stream i / n_embd, column i % n_embd).
__global__ void gr_write_kernel(const float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, float* __restrict__ out,
                                int n, int hc) {
    __shared__ float wsh[16];
    if ((int)threadIdx.x < hc) wsh[threadIdx.x] = 2.0f * sigmoid_f(inject[threadIdx.x] / (float)hc);
    __syncthreads();
    const int64_t total = (int64_t)n * hc;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int c = (int)(i / n);
        const int d = (int)(i % n);
        out[i] = R[i] + block_out[d] * wsh[c];
    }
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

// Workspace bytes for a geometry (the total of the five 16-byte-aligned regions).
uint64_t gr_workspace_bytes(int n, int hc, int hc_lr) {
    GrWorkspaceDesc w;
    gr_workspace_init(w, n * hc, hc_lr);
    return w.total;
}

// gr_read: per-stream RMSNorm -> down GEMV + SiLU -> up gate GEMV -> stream mean (+ optional 4-value injection).
// The caller carves ONE workspace; its five regions (xn, xq, lq, gated, lo) get their pointers from the same table
// gr_workspace_init lays out. A workspace smaller than the geometry needs is refused before anything is launched.
cudaError_t gr_read(const float* R, const void* w_down, const void* w_gate,
                    const void* w_up, const void* w_inject, const float* gamma,
                    float* mixed, float* inject_out, void* workspace, uint64_t ws_bytes,
                    int n, int hc, int hc_lr, float eps, cudaStream_t s) {
    (void)w_up;  // the up projection IS the gate GEMV (w_gate); kept for the reference signature
    if (R == nullptr || w_down == nullptr || w_gate == nullptr || gamma == nullptr || mixed == nullptr) return cudaErrorInvalidValue;
    if (n <= 0 || hc <= 0 || hc > 16 || hc_lr <= 0) return cudaErrorInvalidValue;
    const int hc_dim = n * hc;
    GrWorkspaceDesc w;
    gr_workspace_init(w, hc_dim, hc_lr);
    if (workspace == nullptr || ws_bytes < w.total) return cudaErrorInvalidValue;
    if (native_mmvf && ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)) return cudaErrorInvalidValue;  // pair reads need even sizes
    uint8_t* base = static_cast<uint8_t*>(workspace);
    float* xn = reinterpret_cast<float*>(base + w.off[0]);
    uint16_t* xq = reinterpret_cast<uint16_t*>(base + w.off[1]);
    uint16_t* lq = reinterpret_cast<uint16_t*>(base + w.off[2]);
    float* gated = reinterpret_cast<float*>(base + w.off[3]);
    float* lo = reinterpret_cast<float*>(base + w.off[4]);
    const bool f32 = fp32_activations;
    gr_norm_kernel<<<hc, THREADS, WARPS * 4, s>>>(R, gamma, xn, f32 ? nullptr : xq, n, hc, eps);
    gr_down_kernel<<<hc_lr, THREADS, WARPS * 4, s>>>(f32 ? (const void*)xn : (const void*)xq, f32, native_mmvf, w_down, lo,
                                                     f32 ? nullptr : lq, hc_dim, hc_lr);
    const int gate_bl = (hc_dim + WARPS - 1) / WARPS;
    gr_gate_kernel<<<gate_bl, THREADS, 0, s>>>(f32 ? (const void*)lo : (const void*)lq, f32, native_mmvf, w_gate, gated, hc_dim, hc_lr);
    const int mean_bl = (n + THREADS - 1) / THREADS;
    gr_mean_kernel<<<mean_bl, THREADS, 0, s>>>(gated, mixed, n, hc);
    if (w_inject && inject_out) gr_inject_kernel<<<1, 32 * hc, 0, s>>>(xn, w_inject, inject_out, n, hc);
    return cudaGetLastError();
}

cudaError_t gr_write(const float* R, const float* block_out, const float* inject,
                     float* out, int n, int hc, cudaStream_t s) {
    if (R == nullptr || block_out == nullptr || inject == nullptr || out == nullptr || n <= 0 || hc <= 0 || hc > 16)
        return cudaErrorInvalidValue;
    const int64_t total = (int64_t)n * hc;
    int64_t bl = (total + THREADS - 1) / THREADS;
    if (bl > 1024) bl = 1024;  // the grid-stride loop covers the rest
    gr_write_kernel<<<(int)bl, THREADS, 0, s>>>(R, block_out, inject, out, n, hc);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon
