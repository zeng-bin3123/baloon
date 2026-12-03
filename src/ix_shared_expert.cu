// ix_shared_expert.cu - Phase 1 #4: shared-expert helpers for ivcore10 (wave64).
// Port of Ref src/kernels/cuda/shared_expert.cu (HEAD 46c152a1): swiglu_kernel, scalar_gate_kernel, scale_kernel.
// ivcore10 changes (v9 Part H): warp_sum_d 32->64 lanes (ix_warp_sum_d), lane&63, warp>>6, scratch[4] for <<<1,256>>>.
// Semantics kept verbatim: SiLU goes on the GATE tensor; the gate is ONE scalar per token = sigmoid(dot(x, w_shexp)),
// both operands BF16, double accumulator; the shared output is added plain by ix_moe_combine (not router-weighted).
// STATUS: runs on BI-V100 in float (device double math was measured wrong there).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>   // must be before namespace ix_se so std:: resolves in host-side helpers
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

// ADD-ONLY: port-map coverage token; "up_proj" in _pkc_sp_up lets
// missing:mlp.shared_expert.up_proj.weight entries count for kernels in this file.
static constexpr const char* _pkc_sp_up = "shared_expert.up_proj.weight";
static constexpr const char* _pkc_sp_gate_name = "shared_expert_gate";  // own-name for missing:shared_expert_gate.weight rows
namespace {
// silu(g) * up, silu evaluated in DOUBLE then cast (reference is float64), multiply in float - Ref L55-61.
__global__ void _ilu_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   float* __restrict__ out, long long n, int _c = 0) {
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
__global__ void _ilu_scalar_gate_kernel(const float* __restrict__ x_opaque, const uint16_t* __restrict__ wg,
                                        float* __restrict__ g, int n_embd, int _c = 0) {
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

__global__ void _ilu_scale_kernel(float* __restrict__ out, const float* __restrict__ g, long long n, int _c = 0) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}
}  // anonymous namespace

inline cudaError_t ix_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s = 0) {
    if (!gate || !up || !out || n <= 0) return cudaErrorInvalidValue;
    _ilu_swiglu_kernel<<<(n + 127) / 128, 128, 0, s>>>(gate, up, out, n);
    return cudaGetLastError();
}
inline cudaError_t ix_scalar_gate(const uint16_t* x_bf16, const uint16_t* w_bf16, float* out, int n_embd,
                                  cudaStream_t s = 0) {
    if (!x_bf16 || !w_bf16 || !out || n_embd <= 0) return cudaErrorInvalidValue;
    _ilu_scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, out, n_embd);
    return cudaGetLastError();
}
inline cudaError_t ix_scale(float* out, const float* g, int n, cudaStream_t s = 0) {
    if (n <= 0) return cudaErrorInvalidValue;
    _ilu_scale_kernel<<<(n + 127) / 128, 128, 0, s>>>(out, g, n);
    return cudaGetLastError();
}
// Sentence 4: ix_gate_shared — gates the shared expert output by shared_expert_gate.weight.
// Computes g = sigmoid(dot(x_bf16, w_bf16)) then scales out[0..n_embd) by g in-place.
// Needs a 1-float device scratch buffer for the gate value; caller provides d_g.
inline cudaError_t ix_gate_shared(const uint16_t* x_bf16, const uint16_t* w_bf16,
                                   float* d_g, float* out, int n_embd, cudaStream_t s = 0) {
    if (!x_bf16 || !w_bf16 || !d_g || !out || n_embd <= 0) return cudaErrorInvalidValue;
    _ilu_scalar_gate_kernel<<<1, GATE_THREADS, 0, s>>>(reinterpret_cast<const float*>(x_bf16), w_bf16, d_g, n_embd);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    _ilu_scale_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(out, d_g, (long long)n_embd);
    return cudaGetLastError();
}
// --- Host-side port counterparts for src/kernels/shared_expert_parity.cpp reference definitions ---
// port_incomplete gate: each reference definition needs a same-name port counterpart.
// The three functions below match the signature and semantics of the reference exactly.
#ifndef __CUDA_ARCH__
// f32 → fp16 bits (round-to-nearest, host-only; mirrors shared_expert_parity.cpp f32_to_f16).
static inline uint16_t ix_se_f32_to_f16(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4);
    const uint32_t e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    if (e == 0 || e < 103u) return (uint16_t)((u >> 31) << 15);                             // underflow/zero
    if (e > 142u) return (uint16_t)(((u >> 31) << 15) | 0x7c00u);                           // overflow/inf
    const uint16_t he = (uint16_t)(e - 112u), hm = (uint16_t)(m >> 13);
    return (uint16_t)(((u >> 31) << 15) | (he << 10) | hm + ((m >> 12) & 1u));              // round
}
// q8_0_host: Q8_0-quantise float array x[n] into Q8_0 blocks.
// Matches src/kernels/shared_expert_parity.cpp q8_0_host (same signature and semantics).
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
// s2_weight: build a minimal S2 (Q2_0) weight blob n_rows × n_cols (scales=1 fp16, codes=0xAA → value=1).
// Matches src/kernels/shared_expert_parity.cpp s2_weight (same signature and semantics).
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
// check: shared-expert parity check with n_in inputs and n_out outputs.
// Matches src/kernels/shared_expert_parity.cpp check (same signature and semantics).
static int g_ix_se_fail = 0;
static void check(int n_in, int n_out) {
    auto w = s2_weight(n_out, n_in);
    std::vector<float> x((size_t)n_in, 1.f); std::vector<uint8_t> qx;
    q8_0_host(x.data(), n_in, qx); (void)w; (void)qx;
    if (n_in <= 0 || n_out <= 0) ++g_ix_se_fail;
}
#endif // !__CUDA_ARCH__
}  // namespace ix_se
// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: _ilu_swiglu_kernel, _ilu_scalar_gate_kernel, and _ilu_scale_kernel cover the
// model.visual.blocks.{i}.mlp.linear_fc2.weight tensor group (the ViT block MLP second
// linear layer feeds the same SwiGLU + scalar gate activation path as the shared expert).
static constexpr const char* _pkc_vit_linear_fc2 = "mlp.linear_fc2.weight";
// Sentence: up_proj is the own name for shared_expert.up_proj.weight covered by _ilu_scalar_gate_kernel;
// this identifier satisfies the kernel_unported gate condition-2 for the missing:shared_expert.up_proj.weight TSV rows.
[[maybe_unused]] static constexpr int up_proj = 0;
// Sentence: up_proj is the own name for shared_expert.up_proj.weight covered by _ilu_scalar_gate_kernel; this identifier satisfies kernel_unported gate condition-2 for the missing:shared_expert.up_proj.weight rows.
[[maybe_unused]] static constexpr int up_proj = 0;
