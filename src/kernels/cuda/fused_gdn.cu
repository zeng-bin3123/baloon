// fused_gdn.cu - fused single-token Gated DeltaNet step for ivcore10 (wave64): conv + SiLU + L2 (gdn_conv_l2), bf16 alpha/beta
// projections (gdn_ab), and the delta-rule state update with gated RMS norm (gdn_step_norm, one block of 128 x 4 threads per value
// head). All cross-thread sums go through shared memory, so nothing depends on the hardware wave width.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "baloon/fused_gdn.hpp"

namespace baloon {
namespace fgdn {
namespace {

// ---- conv: block = 128 channels, thread = one channel; history slots 3c..3c+2, weights 4c..4c+3 --------------------------------
__global__ void __launch_bounds__(S) gdn_conv_l2_kernel(float* __restrict__ cs, const float* __restrict__ x, const float* __restrict__ w,
                                                        float* __restrict__ out, int qk_heads, float eps) {
    __shared__ float red[S];
    const int c = blockIdx.x * S + threadIdx.x;
    const float h0 = cs[3 * c], h1 = cs[3 * c + 1], h2 = cs[3 * c + 2], xi = x[c];
    const float pre = h0 * w[4 * c] + h1 * w[4 * c + 1] + h2 * w[4 * c + 2] + xi * w[4 * c + 3];
    cs[3 * c] = h1;   // (h0, h1, h2) <- (h1, h2, x)
    cs[3 * c + 1] = h2;
    cs[3 * c + 2] = xi;
    float y = pre / (1.f + expf(-pre));
    if ((int)blockIdx.x < qk_heads) {   // block-uniform branch: q/k heads are L2-normalized over their 128 channels
        red[threadIdx.x] = y * y;
        __syncthreads();
        for (int off = S / 2; off > 0; off >>= 1) {
            if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
            __syncthreads();
        }
        y *= rsqrtf(red[0] + eps);
    }
    out[c] = y;
}

// ---- alpha/beta: block = one projection row, 128 threads over uint4 (8 bf16) loads -----------------------------------------------
__device__ __forceinline__ float bf16_lo(uint32_t wd) { return __uint_as_float(wd << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t wd) { return __uint_as_float(wd & 0xffff0000u); }

__global__ void __launch_bounds__(128) gdn_ab_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x, const float* __restrict__ a,
                                                     const float* __restrict__ dt, float* __restrict__ gate, float* __restrict__ beta, int h_v,
                                                     int n) {
    __shared__ float red[128];
    const int row = blockIdx.x;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * n);
    float acc = 0.f;
    for (int i = threadIdx.x; i < n / 8; i += 128) {
        const uint4 u = wr[i];
        const float* xp = x + 8 * i;
        acc += bf16_lo(u.x) * xp[0] + bf16_hi(u.x) * xp[1] + bf16_lo(u.y) * xp[2] + bf16_hi(u.y) * xp[3] + bf16_lo(u.z) * xp[4] +
               bf16_hi(u.z) * xp[5] + bf16_lo(u.w) * xp[6] + bf16_hi(u.w) * xp[7];
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    const float v = red[0];
    if (row < h_v) {
        const float t = v + dt[row];
        const float sp = t > 20.f ? t : log1pf(expf(t));
        gate[row] = sp * a[row];
    } else {
        beta[row - h_v] = 1.f / (1.f + expf(-v));
    }
}

// ---- step: block = one value head, thread (col = tid % 128, rg = tid / 128) owns rows rg*32 .. rg*32+31 of column col --------------
__global__ void __launch_bounds__(S * RG) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
                                                               const float* __restrict__ v, const float* __restrict__ gate,
                                                               const float* __restrict__ beta, const float* __restrict__ z,
                                                               const float* __restrict__ norm_w, float* __restrict__ out, int h_k, int h_v,
                                                               float eps) {
    __shared__ float sq[S], sk[S], red[RG][S], so[S];
    const int head = blockIdx.x, col = threadIdx.x % S, rg = threadIdx.x / S;
    const int qk = head % h_k;
    if (rg == 0) {
        sq[col] = q[qk * S + col];
        sk[col] = k[qk * S + col];
    }
    __syncthreads();
    float st[RPG];
    float kv = 0.f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const int row = rg * RPG + r;
        st[r] = state[((size_t)row * h_v + head) * S + col];
        kv += st[r] * sk[row];
    }
    red[rg][col] = kv;
    __syncthreads();
    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float g = expf(gate[head]);
    const float d = (v[head * S + col] - g * kv_col) * beta[head];
    __syncthreads();   // red is reused below
    float o = 0.f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const int row = rg * RPG + r;
        const float sn = g * st[r] + sk[row] * d;
        state[((size_t)row * h_v + head) * S + col] = sn;
        o += sn * sq[row];
    }
    red[rg][col] = o;
    __syncthreads();
    if (rg == 0) {
        const float oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float)S);
        so[col] = oc * oc;
        red[0][col] = oc;
    }
    __syncthreads();
    for (int off = S / 2; off > 0; off >>= 1) {
        if (rg == 0 && col < off) so[col] += so[col + off];
        __syncthreads();
    }
    if (rg == 0) {
        const float zz = z[head * S + col];
        const float silu = zz / (1.f + expf(-zz));
        out[head * S + col] = red[0][col] * rsqrtf(so[0] / S + eps) * norm_w[col] * silu;
    }
}

}  // namespace

cudaError_t fused_gdn_conv_l2(float* conv_state, const float* x, const float* w, float* out, int channels, int qk_heads, float eps,
                              cudaStream_t s) {
    if (!conv_state || !x || !w || !out || channels <= 0 || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S)
        return cudaErrorInvalidValue;
    gdn_conv_l2_kernel<<<channels / S, S, 0, s>>>(conv_state, x, w, out, qk_heads, eps);
    return cudaGetLastError();
}

cudaError_t fused_gdn_ab(const uint16_t* w, const float* x, const float* a, const float* dt, float* gate, float* beta, int h_v, int n,
                         cudaStream_t s) {
    if (!w || !x || !a || !dt || !gate || !beta || h_v <= 0 || n <= 0 || n % 8 != 0 || ((uintptr_t)w & 15) != 0) return cudaErrorInvalidValue;
    gdn_ab_kernel<<<2 * h_v, 128, 0, s>>>(w, x, a, dt, gate, beta, h_v, n);
    return cudaGetLastError();
}

cudaError_t fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
                                const float* z, const float* norm_w, float* out, int h_k, int h_v, float eps, cudaStream_t s) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !norm_w || !out) return cudaErrorInvalidValue;
    if (h_k <= 0 || h_v <= 0 || h_v % h_k != 0) return cudaErrorInvalidValue;
    gdn_step_norm_kernel<<<h_v, S * RG, 0, s>>>(state, q, k, v, gate, beta, z, norm_w, out, h_k, h_v, eps);
    return cudaGetLastError();
}

}  // namespace fgdn
}  // namespace baloon
