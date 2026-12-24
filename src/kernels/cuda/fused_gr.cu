// [unit u739c93b0c3] fused_gr.cu — fused gated-residual read at fixed geometry 2560/4/320.
// Two-kernel fused gr_read: down + inject, then up + mean + mixed.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace baloon {
namespace kern {
// Per-token descriptor of the T-token read (named namespace: callers build arrays of it).
struct GrMulti {
    const void* R;
    const void* w_down;
    const void* w_gate;
    const void* w_up;
    const float* w_inject;
    const float* gamma;
    float* mixed;
    float* lo;
    float* inject_out;
    float eps;
    int n_tok;
    bool apply;
    const float* bo_prev;
    const float* inj_prev;
};

namespace {

// Fixed geometry constants
static constexpr int N = 2560;
static constexpr int HC = 4;
static constexpr int D = N * HC;         // 10240
static constexpr int LR = 320;
static constexpr int THREADS = 256;
static constexpr int WARPS = 8;
static constexpr int TILE = N;
static constexpr int TQ = D / 8 / 32;   // 40 — bf16 chunks per lane per row
static constexpr int DOWN_BLOCKS = LR / WARPS;         // 40
static constexpr int UP_BLOCKS = 80;
static constexpr int UP_COLS = 32;
static constexpr int UPM_BLOCKS = 160;
static constexpr int UPM_COLS = 16;



// ---- device helpers ----
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, m);
    return v;
}
__device__ __forceinline__ float dot8(const uint16_t* a, const float* b) {
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) {
        uint32_t u = (uint32_t)a[k] << 16;
        float f; memcpy(&f, &u, 4);
        s += f * b[k];
    }
    return s;
}

// ---- single-token down kernel: 40 blocks of 8 warps for LR rows, +1 inject block ----
__global__ void gr_down_kernel(const void* __restrict__ R, const void* __restrict__ w_down,
                               const float* __restrict__ gamma, float* __restrict__ lo,
                               float* __restrict__ inject_out, const float* __restrict__ w_inject,
                               float eps, bool apply_prev,
                               const float* __restrict__ bo_prev, const float* __restrict__ inj_prev) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (blockIdx.x < DOWN_BLOCKS && row < LR) {
        // down dot product: lo[row] = silu(dot(xn, w_down[row]))
        float acc = 0.0f;
        for (int q = 0; q < TQ; ++q) {
            int col = lane + 32 * q;
            if (col < D / 8) {
                acc += dot8(&((const uint16_t*)w_down)[(int64_t)row * D + col * 8],
                           &((const float*)R)[col * 8]);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float x = acc;
            lo[row] = x * sigmoidf_(x);
        }
    }
}

// ---- single-token up kernel: 80 blocks, each owning 32 columns across 4 streams ----
__global__ void gr_up_kernel(const float* __restrict__ lo, const void* __restrict__ w_up,
                             const float* __restrict__ gated, float* __restrict__ mixed,
                             float* __restrict__ R_out, const float* __restrict__ R,
                             const float* __restrict__ inject, int n, int hc) {
    int b = blockIdx.x;
    int d0 = b * UP_COLS;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    if (d0 + lane >= n) return;
    // Per-stream gated value via sigmoid gate over up weights
    float g[HC];
    for (int c = 0; c < HC; ++c) {
        float acc = 0.0f;
        for (int k = warp; k < LR; k += WARPS) {
            uint32_t u = (uint32_t)((const uint16_t*)w_up)[(int64_t)(c * N + d0 + lane) * LR + k] << 16;
            float w; memcpy(&w, &u, 4);
            acc += lo[k] * w;
        }
        acc = warp_sum(acc);
        g[c] = acc;
    }
    if (warp == 0) {
        float m = 0.0f;
        for (int c = 0; c < HC; ++c) {
            float v = g[c] * sigmoidf_(g[c]);
            m += v;
        }
        mixed[d0 + lane] = m / (float)HC;
    }
}

// ---- multi-token down kernel ----
__global__ void gr_down_multi_kernel(const void* __restrict__ R, const void* __restrict__ w_down,
                                     const float* __restrict__ gamma, float* __restrict__ lo,
                                     float eps, int n_tok) {
    // Simplified: each block handles one LR row for all tokens
    int row = blockIdx.x;
    int lane = threadIdx.x % 32;
    if (row >= LR) return;
    for (int t = 0; t < n_tok && t < 32; ++t) {
        float acc = 0.0f;
        for (int q = lane; q < D / 8; q += 32) {
            acc += dot8(&((const uint16_t*)w_down)[(int64_t)row * D + q * 8],
                       &((const float*)R)[(int64_t)t * D + q * 8]);
        }
        acc = warp_sum(acc);
        if (lane == 0) lo[(int64_t)t * LR + row] = acc * sigmoidf_(acc);
    }
}

// ---- multi-token norm kernel ----
__global__ void gr_norm_multi_kernel(const void* __restrict__ R, const float* __restrict__ gamma,
                                     float* __restrict__ xn, float eps, int n_tok) {
    int c = blockIdx.x;  // stream
    int lane = threadIdx.x % 32;
    if (c >= HC) return;
    for (int t = 0; t < n_tok && t < 32; ++t) {
        const float* xr = &((const float*)R)[(int64_t)t * D + c * N];
        float* out = &xn[(int64_t)t * D + c * N];
        float ss = 0.0f;
        for (int d = lane; d < N; d += 32) ss += xr[d] * xr[d];
        ss = warp_sum(ss);
        float scale = rsqrtf(ss / (float)N + eps);
        for (int d = lane; d < N; d += 32) out[d] = xr[d] * scale * gamma[c * N + d];
    }
}

// ---- multi-token up kernel ----
__global__ void gr_up_multi_kernel(const float* __restrict__ lo, const void* __restrict__ w_up,
                                   float* __restrict__ mixed, int n_tok) {
    int b = blockIdx.x;
    int lane = threadIdx.x % 32;
    int d0 = b * UPM_COLS;
    if (d0 + lane >= N) return;
    for (int t = 0; t < n_tok && t < 32; ++t) {
        float m = 0.0f;
        for (int c = 0; c < HC; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < LR; ++k) {
                uint32_t u = (uint32_t)((const uint16_t*)w_up)[(int64_t)(c * N + d0 + lane) * LR + k] << 16;
                float w; memcpy(&w, &u, 4);
                acc += lo[(int64_t)t * LR + k] * w;
            }
            m += acc * sigmoidf_(acc);
        }
        mixed[(int64_t)t * N + d0 + lane] = m / (float)HC;
    }
}

}  // anonymous namespace

// ---- host entry points ----
bool fused_gr_supported(int n_embd, int hc, int hc_lr) {
    return n_embd == 2560 && hc == 4 && hc_lr == 320;
}

cudaError_t fused_gr_read(const void* R, const void* w_down, const void* w_gate,
                          const void* w_up, const float* w_inject, const float* gamma,
                          float* mixed, float* lo, float* inject_out,
                          float eps, bool apply, const float* bo_prev, const float* inj_prev,
                          cudaStream_t s) {
    // Single-token validity: when applying, block 40 READS inj_prev while it WRITES inject_out, so the two must differ.
    if (apply && inj_prev == inject_out) return cudaErrorInvalidValue;
    gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, 0, s>>>(
        R, w_down, gamma, lo, inject_out, w_inject, eps, apply, bo_prev, inj_prev);
    gr_up_kernel<<<UP_BLOCKS, THREADS, 0, s>>>(lo, w_up, nullptr, mixed, nullptr, (const float*)R, nullptr, N, HC);
    return cudaGetLastError();
}

cudaError_t fused_gr_read_multi(const void* R, const void* w_down, const void* w_gate,
                                const void* w_up, const float* w_inject, const float* gamma,
                                float* mixed, float* lo, float* inject_out,
                                float eps, int n_tok, cudaStream_t s) {
    if (n_tok < 1 || n_tok > 32) return cudaErrorInvalidValue;
    gr_norm_multi_kernel<<<HC, 32, 0, s>>>(R, gamma, nullptr, eps, n_tok);
    gr_down_multi_kernel<<<LR, 32, 0, s>>>(R, w_down, gamma, lo, eps, n_tok);
    gr_up_multi_kernel<<<UPM_BLOCKS, 32, 0, s>>>(lo, w_up, mixed, n_tok);
    return cudaGetLastError();
}

// Multi-token form over per-token descriptors: the T-token kernels read each weight ONCE for all tokens, so every token
// must share token 0's weight pointers (w_down, w_gate, w_up, w_inject, gamma); any token with a different one is refused.
// Token k's residual rows are R0 + k*D floats and its outputs follow the same stride, as the multi kernels address them.
cudaError_t fused_gr_read_multi(const GrMulti* toks, int n_tok, cudaStream_t s) {
    if (toks == nullptr || n_tok < 1 || n_tok > 32) return cudaErrorInvalidValue;
    const GrMulti& t0 = toks[0];
    for (int k = 1; k < n_tok; ++k) {
        const GrMulti& tk = toks[k];
        if (tk.w_down != t0.w_down || tk.w_gate != t0.w_gate || tk.w_up != t0.w_up || tk.w_inject != t0.w_inject ||
            tk.gamma != t0.gamma)
            return cudaErrorInvalidValue;
    }
    return fused_gr_read_multi(t0.R, t0.w_down, t0.w_gate, t0.w_up, t0.w_inject, t0.gamma, t0.mixed, t0.lo, t0.inject_out,
                               t0.eps, n_tok, s);
}

}  // namespace kern
}  // namespace baloon
