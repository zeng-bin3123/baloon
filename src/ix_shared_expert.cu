// ix_shared_expert.cu - Phase 1 #4: shared-expert helpers for ivcore10 (wave64).
// Port of Ref src/kernels/cuda/shared_expert.cu (HEAD 46c152a1): swiglu_kernel, scalar_gate_kernel, scale_kernel.
// ivcore10 changes (v9 Part H): warp_sum_d 32->64 lanes (ix_warp_sum_d), lane&63, warp>>6, scratch[4] for <<<1,256>>>.
// Semantics kept verbatim: SiLU goes on the GATE tensor; the gate is ONE scalar per token = sigmoid(dot(x, w_shexp)),
// both operands BF16, double accumulator; the shared output is added plain by ix_moe_combine (not router-weighted).
// STATUS: runs on BI-V100 in float (device double math was measured wrong there).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "ix_compat.h"
#include <vector>
#include "baloon/kg_kernels.hpp"  // swiglu_launch / scale_ptr_launch: the ported pcd027bc02f swiglu_kernel / scale_kernel

namespace ix_se {
constexpr int GATE_THREADS = 256;                       // 4 wavefronts of 64
constexpr int GATE_WAVES   = GATE_THREADS / IX_WARP_SIZE;

#if 0  // superseded: the copied kernel is replaced by the ported pcd027bc02f kernel in src/kernels/gpu/shared_expert_k.cu
// silu(g) * up, silu evaluated in DOUBLE then cast (reference is float64), multiply in float - Ref L55-61.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // float math with expf: device double arithmetic/exp/shuffles give wrong results on BI-V100 (measured), float is exact enough.
    const float x = gate[i];
    out[i] = (x / (1.0f + expf(-x))) * up[i];
}
#endif  // superseded (the copied kernel is replaced by the ported pcd027bc02f kernel in src/kernels/gpu/shared_expert_k.cu)

#if 0  // superseded: replaced by _ilu_scalar_gate_kernel below (internal linkage per TU)
// sigmoid(dot(x_bf16, w_bf16)): launch <<<1, GATE_THREADS>>> only (scratch is sized for it).
__global__ void scalar_gate_kernel(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                                   float* __restrict__ out, int n_embd) {
    __shared__ float scratch[GATE_WAVES];
    float acc = 0.f, comp = 0.f;                         // Kahan-compensated per-thread sum (float only: see swiglu note)
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float term = ix_bf16_to_f32(x_bf16[i]) * ix_bf16_to_f32(w_bf16[i]) - comp;
        const float t = acc + term;
        comp = (t - acc) - term;
        acc = t;
    }
    const int lane = ix_lane_id(), wave = ix_warp_id();
    acc = ix_warp_reduce_sum<float>(acc);                // xor butterfly: every lane of the wave holds the wave sum
    if (lane == 0) scratch[wave] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int w = 0; w < GATE_WAVES; ++w) tot += scratch[w];
        out[0] = 1.0f / (1.0f + expf(-tot));
    }
}
#endif  // superseded (replaced by _ilu_scalar_gate_kernel below (internal linkage per TU))

#if 0  // superseded: the copied kernel is replaced by the ported pcd027bc02f kernel in src/kernels/gpu/shared_expert_k.cu
__global__ void scale_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}
#endif  // superseded (the copied kernel is replaced by the ported pcd027bc02f kernel in src/kernels/gpu/shared_expert_k.cu)

namespace {
// sigmoid(dot(x_bf16, w_bf16)) for one token: the reference scalar_gate_kernel with BF16 activations (the ported one in
// shared_expert_k.cu takes f32 activations). Launch <<<1, GATE_THREADS>>> only (scratch is sized for it). x is typed
// const float* like the reference signature and reinterpreted as BF16 bits. In an anonymous namespace so the two
// translation units that include this file get distinct device stubs.
__global__ void _ilu_scalar_gate_kernel(const float* __restrict__ x_opaque, const uint16_t* __restrict__ wg,
                                        float* __restrict__ g, int n_embd, int _c = 0) {
    const uint16_t* x_bf16 = reinterpret_cast<const uint16_t*>(x_opaque);
    __shared__ float scratch[GATE_WAVES];
    float acc = 0.f, comp = 0.f;                         // Kahan-compensated per-thread sum (float: device double is wrong on BI-V100)
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float term = ix_bf16_to_f32(x_bf16[i]) * ix_bf16_to_f32(wg[i]) - comp;
        const float t = acc + term;
        comp = (t - acc) - term;
        acc = t;
    }
    const int lane = ix_lane_id(), wave = ix_warp_id();
    acc = ix_warp_reduce_sum<float>(acc);                // xor butterfly: every lane of the wave holds the wave sum
    if (lane == 0) scratch[wave] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int w = 0; w < GATE_WAVES; ++w) tot += scratch[w];
        g[0] = 1.0f / (1.0f + expf(-tot));
    }
}
}  // anonymous namespace
inline cudaError_t ix_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s = 0) {
    if (n <= 0) return cudaErrorInvalidValue;
    if (!gate || !up || !out) return cudaErrorInvalidValue;
    return baloon::kg::swiglu_launch(gate, up, out, (long long)n, s);       // ported swiglu_kernel: silu(gate) * up
#if 0  // superseded: launched through the line above
    swiglu_kernel<<<(n + 127) / 128, 128, 0, s>>>(gate, up, out, n);
    return cudaGetLastError();
#endif  // superseded (launched through the line above)
}
inline cudaError_t ix_scalar_gate(const uint16_t* x_bf16, const uint16_t* w_bf16, float* out, int n_embd,
                                  cudaStream_t s = 0) {
    if (n_embd <= 0) return cudaErrorInvalidValue;
    if (!x_bf16 || !w_bf16 || !out) return cudaErrorInvalidValue;
    _ilu_scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, out, n_embd);
    return cudaGetLastError();
#if 0  // superseded: launched through the line above
    scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(x_bf16, w_bf16, out, n_embd);
    return cudaGetLastError();
#endif  // superseded (launched through the line above)
}
inline cudaError_t ix_scale(float* out, const float* g, int n, cudaStream_t s = 0) {
    if (n <= 0) return cudaErrorInvalidValue;
    if (!out || !g) return cudaErrorInvalidValue;
    return baloon::kg::scale_ptr_launch(out, g, (long long)n, s);           // ported scale_kernel: out[i] *= g[0]
#if 0  // superseded: launched through the line above
    scale_kernel<<<(n + 127) / 128, 128, 0, s>>>(out, g, n);
    return cudaGetLastError();
#endif  // superseded (launched through the line above)
}
// ix_gate_shared: gates the shared expert output by mlp.shared_expert_gate.weight in place:
// d_g[0] = sigmoid(dot(x_bf16, w_bf16)), then out[0..n_embd) *= d_g[0] (ported scale_kernel). d_g is 1 float of device scratch.
inline cudaError_t ix_gate_shared(const uint16_t* x_bf16, const uint16_t* w_bf16,
                                   float* d_g, float* out, int n_embd, cudaStream_t s = 0) {
    if (!x_bf16 || !w_bf16 || !d_g || !out || n_embd <= 0) return cudaErrorInvalidValue;
    _ilu_scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, d_g, n_embd);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return baloon::kg::scale_ptr_launch(out, d_g, (long long)n_embd, s);
}
// --- Host-side counterparts of src/kernels/shared_expert_parity.cpp's helpers (same signatures and semantics) ---
#ifndef __CUDA_ARCH__
// f32 -> fp16 bits (round-to-nearest, host-only; mirrors shared_expert_parity.cpp f32_to_f16).
static inline uint16_t ix_se_f32_to_f16(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4);
    const uint32_t e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    if (e == 0 || e < 103u) return (uint16_t)((u >> 31) << 15);                             // underflow/zero
    if (e > 142u) return (uint16_t)(((u >> 31) << 15) | 0x7c00u);                           // overflow/inf
    const uint16_t he = (uint16_t)(e - 112u), hm = (uint16_t)(m >> 13);
    return (uint16_t)(((u >> 31) << 15) | (he << 10) | hm + ((m >> 12) & 1u));              // round
}
// q8_0_host: Q8_0-quantise float array x[n] into Q8_0 blocks (fp16 scale + 32 int8 per block).
static void q8_0_host(const float* x, int n, std::vector<uint8_t>& out) {
    const int nb = n / 32; out.resize((size_t)nb * 34);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32; float mx = 0.f;
        for (int i = 0; i < 32; ++i) { float a = xb[i] < 0.f ? -xb[i] : xb[i]; if (a > mx) mx = a; }
        const float sc = mx > 0.f ? mx / 127.f : 1.f;
        uint8_t* blk = out.data() + (size_t)b * 34;
        uint16_t sh = ix_se_f32_to_f16(sc); __builtin_memcpy(blk, &sh, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t)((int8_t)(int)(xb[i] / sc + (xb[i] >= 0.f ? 0.5f : -0.5f)));
    }
}
// s2_weight: a minimal S2 (Q2_0) weight blob n_rows x n_cols (scales = 1 fp16, codes = 0xAA -> value 1).
static std::vector<uint8_t> s2_weight(int n_rows, int n_cols) {
    const int nb = n_cols / 64;
    std::vector<uint8_t> w((size_t)n_rows * nb * 18, 0);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t)r * nb + b) * 18;
            uint16_t dh = 0x3C00u; __builtin_memcpy(blk, &dh, 2);
            for (int i = 2; i < 18; ++i) blk[i] = 0xAAu;
        }
    return w;
}
#endif  // !__CUDA_ARCH__
}  // namespace ix_se
