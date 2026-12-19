// prefill_kernels_api.hpp - host entry points of the batched prompt-path CUDA kernels (src/prefill/kernels.cu).
// All pointers are device pointers; every wrapper launches on the default stream and returns 0 on success, a CUDA error
// code otherwise, and -1 on invalid arguments (nothing launched).
#pragma once
#include <cstdint>

namespace baloon {
namespace pk {

#ifndef BALOON_PK_GEOMETRY_IN_TU
constexpr int N = 2560;
#endif
constexpr int HC = 4;
constexpr int D = N * HC;
constexpr int LR = 320;
#ifndef BALOON_PK_GEOMETRY_IN_TU
constexpr int S = 128;
#endif
constexpr int HK = 16;
constexpr int HV = 48;
constexpr int C = 10240;
#ifndef BALOON_PK_GEOMETRY_IN_TU
constexpr int RG = 4;
#endif
constexpr int kRoutedK = 10, kExperts = 512;
constexpr int64_t kBlobBytes = 1382400;
constexpr int64_t kGuOff = 0, kDownOff = 1280 * 640, kGuScaleOff = kDownOff + 2560 * 160,
                  kDownScaleOff = kGuScaleOff + 1280 * 40 * 2;

#ifndef BALOON_PK_GEOMETRY_IN_TU
inline int64_t blocks_for(int64_t n, int64_t t) { return (n + t - 1) / t; }
#endif

// hyper-connection (residual [T][4][2560])
int gr_norm(const float* x, float* out, int T, float eps);                                  // rms over the 4 streams of a token
int gr_mix(const float* x, const float* coef, int ld, float* out, int T);                   // out[t][d] = sum_c coef[t*ld+c]*x[t][c][d]
int gr_write(const float* res, const float* y, const float* inj, int ld, float* out, int T);// out = res + inj[t*ld+c]*y[t][d]
int gr_broadcast(const float* e, float* out, int T);                                        // out[t][c][d] = e[t][d]
int gr_silu(const float* x, float* out, int64_t n);

// gated delta net
int gdn_gates(const float* a, const float* b, const float* a_log, const float* dt_bias, float* g, float* beta, int T);
int gdn_conv(const float* x, const float* w, float* state, float* out, int T);              // causal width-4 depthwise conv + silu
int gdn_l2(float* qkv, int T, float eps);                                                   // l2-normalise the 2*HK q/k heads in place
int gdn_recurrence(const float* qkv, const float* g, const float* beta, float* state, float* out, int T);

// MoE
int route(const float* logits, int32_t* ids, float* wts, int T);
int blob_dequant(const uint8_t* blob, float* gu_out, float* d_out);
int blob_dequant_f16(const uint8_t* blob, uint16_t* gu_out, uint16_t* d_out);
int swiglu_pair(const float* gate, const float* up, float* out, int64_t n);
int swiglu_interleaved(const float* in, float* out, int rows, int width);                   // in: [rows][2*width] (g,u interleaved)
int gather_rows16(const uint16_t* src, const int32_t* idx, uint16_t* dst, int rows, int width);
int moe_combine(const float* expert_out, const float* wts, const float* shared, float* out, int T);

// QSA helpers
int rms_rows(const float* x, const float* w, float* out, int rows, int width, float eps);
int rope(float* x, const int32_t* pos, int T, int heads, int head_dim, float theta);
int split_q(const float* qfull, float* q, float* gate, int T);
int gate_attn(const float* attn, const float* gate, float* out, int T);
int kv_append(const float* k, int8_t* kq, uint16_t* ks, int64_t base_row, int T);           // int8 rows + 4 fp16 scale bits per row

int to_bf16(const float* x, uint16_t* out, int64_t n);
int to_f16(const float* x, uint16_t* out, int64_t n);

// Adds to *bad_count (device int, caller-zeroed) the number of ids outside [0, kExperts).
int route_ids_bad(const int32_t* ids, int64_t n, int* bad_count);

}  // namespace pk
}  // namespace baloon

// ---- device code: compiled only by the translation unit that defines BALOON_PK_DEFINE_KERNELS (src/prefill/kernels.cu) ----
#ifdef BALOON_PK_DEFINE_KERNELS
#include <cuda_runtime.h>
#include <cmath>
namespace baloon {
namespace pk {
namespace {

constexpr int TH = 256;  // threads per block of the flat kernels

// ---- device helpers ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
// f32 -> bf16 bits, round to nearest even (NaN keeps a quiet payload)
__device__ __forceinline__ uint16_t bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// f16 bits -> f32 (exact, handles subnormals/inf/nan)
__device__ __forceinline__ float hf(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { int sh = 0; uint32_t mm = m; while (!(mm & 0x400u)) { mm <<= 1; ++sh; } u = s | ((uint32_t)(113 - sh) << 23) | ((mm & 0x3FFu) << 13); }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    return __uint_as_float(u);
}
// f32 -> f16 bits, round to nearest even
__device__ __forceinline__ uint16_t f16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t e = (int32_t)((u >> 23) & 0xFFu);
    uint32_t m = u & 0x7FFFFFu;
    if (e == 255) return (uint16_t)(s | 0x7C00u | (m ? 0x200u | (m >> 13) : 0u));
    int32_t he = e - 127 + 15;
    if (he >= 31) return (uint16_t)(s | 0x7C00u);
    if (he <= 0) {
        if (he < -10) return (uint16_t)s;
        m |= 0x800000u;
        const int sh = 14 - he;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t)(s | r);
    }
    uint32_t r = ((uint32_t)he << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(s | r);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 32; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}
// Block sum over blockDim.x threads (<= 1024): shared-memory tree, independent of the wave width. Every thread gets
// the total. `sh` must hold blockDim.x floats.
__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

int check() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
}
unsigned grid(int64_t n) { return (unsigned)blocks_for(n, TH); }

}  // namespace
}  // namespace pk
}  // namespace baloon
#endif  // BALOON_PK_DEFINE_KERNELS
