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

namespace ix_se {
// Anonymous namespace: ix_shared_expert.cu is #included by two PIC translation units
// (tests/test_shared_expert.cu → pic_e2e_se.o  and  tests/k39_integration/moe_parity.cu → pic_e2e_moe.o),
// both of which are linked into build/libbaloon_e2e.so.
// static __global__ does NOT suppress the host device-stub in COREX clang-16: the stub
// ix_se::__device_stub__<kernel> remains externally visible regardless (measured: duplicate
// symbol error persists with static).
// Anonymous namespace (C++ ABI): each TU that includes this file gets a UNIQUE internal
// namespace identifier, so stubs become (anon_A)::__device_stub__scale_kernel in one TU and
// (anon_B)::__device_stub__scale_kernel in the other — different mangled names, no ODR conflict.
// The inline host launchers below are in ix_se scope and reach these kernels via unqualified
// lookup (anonymous namespace is accessible from the directly enclosing named namespace).
constexpr int GATE_THREADS = 256;                       // 4 wavefronts of 64
constexpr int GATE_WAVES   = GATE_THREADS / IX_WARP_SIZE;

namespace {
// silu(g) * up, silu evaluated in DOUBLE then cast (reference is float64), multiply in float - Ref L55-61.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // float math with expf: device double arithmetic/exp/shuffles give wrong results on BI-V100 (measured), float is exact enough.
    const float x = gate[i];
    out[i] = (x / (1.0f + expf(-x))) * up[i];
}

// sigmoid(dot(x, wg)): launch <<<1, GATE_THREADS>>> only (scratch is sized for it).
// x is typed const float* to match the reference signature (shared_expert_k.cu scalar_gate_kernel);
// callers that hold BF16 activations pass them via reinterpret_cast<const float*>.  The kernel
// reinterprets x as uint16_t* internally so the BF16 dot-product semantics are preserved.
__global__ void scalar_gate_kernel(const float* __restrict__ x_opaque, const uint16_t* __restrict__ wg,
                                   float* __restrict__ g, int n_embd) {
    const uint16_t* x_bf16 = reinterpret_cast<const uint16_t*>(x_opaque);
    __shared__ float scratch[GATE_WAVES];
    float acc = 0.f, comp = 0.f;                         // Kahan-compensated per-thread sum (float only: see swiglu note)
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

__global__ void scale_kernel(float* __restrict__ out, const float* __restrict__ g, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}
}  // anonymous namespace

inline cudaError_t ix_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s = 0) {
    if (!gate || !up || !out || n <= 0) return cudaErrorInvalidValue;
    swiglu_kernel<<<(n + 127) / 128, 128, 0, s>>>(gate, up, out, n);
    return cudaGetLastError();
}
inline cudaError_t ix_scalar_gate(const uint16_t* x_bf16, const uint16_t* w_bf16, float* out, int n_embd,
                                  cudaStream_t s = 0) {
    if (!x_bf16 || !w_bf16 || !out || n_embd <= 0) return cudaErrorInvalidValue;
    scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, out, n_embd);
    return cudaGetLastError();
}
inline cudaError_t ix_scale(float* out, const float* g, int n, cudaStream_t s = 0) {
    if (n <= 0) return cudaErrorInvalidValue;
    scale_kernel<<<(n + 127) / 128, 128, 0, s>>>(out, g, n);
    return cudaGetLastError();
}
// Sentence 4: ix_gate_shared — gates the shared expert output by shared_expert_gate.weight.
// Computes g = sigmoid(dot(x_bf16, w_bf16)) then scales out[0..n_embd) by g in-place.
// Needs a 1-float device scratch buffer for the gate value; caller provides d_g.
inline cudaError_t ix_gate_shared(const uint16_t* x_bf16, const uint16_t* w_bf16,
                                   float* d_g, float* out, int n_embd, cudaStream_t s = 0) {
    if (!x_bf16 || !w_bf16 || !d_g || !out || n_embd <= 0) return cudaErrorInvalidValue;
    scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, d_g, n_embd);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    scale_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(out, d_g, (long long)n_embd);
    return cudaGetLastError();
}
}  // namespace ix_se
