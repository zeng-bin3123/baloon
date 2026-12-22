// qwen35_bf16.hpp - the bf16 rounding points of the implementation (Qwen3_5MoeForCausalLM in bf16 on the CPU, torch).
// torch holds every activation as a bf16 tensor: each Linear's input and output, the residual stream after every add,
// the elementwise products, and the MoE accumulator into which index_add_ adds one expert at a time.  The port keeps
// f32 activations and rounds them at the same points:
//   round_bf16_inplace  - to_bf16_kernel (kg::f32_to_bf16_bulk, ties to even, as torch's f32 -> bf16) then dequant_kernel
//                         (kern::dequant_f32, BF16 type 30) back to f32, whose values are then exactly the bf16 ones.
//   the kernels below   - the products whose intermediate torch rounds and no ported kernel does: silu(gate) then
//                         * up, the expert weight product, and the sigmoid of the shared expert gate.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "baloon/kern_cuda_misc.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace qwen35 {
// x[0..n) = bf16(x[0..n)), held as f32; bits holds n uint16 of scratch.
inline cudaError_t round_bf16_inplace(float* x, uint16_t* bits, long long n, cudaStream_t s) {
    cudaError_t e = kg::f32_to_bf16_bulk(x, bits, n, s);
    if (e == cudaSuccess) e = kern::dequant_f32(30, bits, x, n, s);
    return e;
}

#if defined(__CUDACC__) || defined(__HIP__) || defined(__CUDA__)
namespace bf16emu {
// f32 -> bf16 -> f32, round to nearest even (torch's conversion); inf and nan pass unchanged.
static __device__ __forceinline__ float r(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// h[i] = bf16(bf16(silu(g[i])) * u[i]) for g, u already bf16: torch's act_fn(gate) * up on bf16 tensors.
static __global__ void silu_mul_kernel(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    h[i] = r(r(x / (1.0f + __expf(-x))) * u[i]);
}

// h[i] = bf16(silu(g[i])): rounds silu to bf16 for the act_fn tensor before the product with up.
static __global__ void silu_bf16_kernel(const float* g, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    h[i] = r(x / (1.0f + __expf(-x)));
}

// p[i*n + d] = bf16(bf16(part[i*n + d]) * bf16(w[i])): an expert's bf16 down_proj output times its bf16 routing weight.
static __global__ void scale_parts_kernel(const float* part, const float* w, float* p, int n, int k) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    for (int i = 0; i < k; ++i) p[(size_t)i * n + d] = r(r(part[(size_t)i * n + d]) * r(w[i]));
}

// p[d] = bf16(bf16(sigmoid(bf16(*gl))) * bf16(down[d])): torch's sigmoid(shared_expert_gate(x)) * shared_expert(x).
static __global__ void shared_scale_kernel(const float* gl, const float* down, float* p, int n) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    const float sg = r(1.0f / (1.0f + __expf(-r(*gl))));
    p[d] = r(sg * r(down[d]));
}

// x[i] = bf16(x[i] * y[i]): the product of two bf16 tensors.
static __global__ void mul_kernel(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = r(x[i] * y[i]);
}

// x[i] = bf16(w[i % cols] * x[i]): a bf16 weight row broadcast over the rows of a bf16 tensor.
static __global__ void mul_row_kernel(float* x, const float* w, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = r(w[i % cols] * x[i]);
}

static __global__ void fill_kernel(float* x, float v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}
}  // namespace bf16emu

inline cudaError_t silu_mul_bf16(const float* g, const float* u, float* h, int n, cudaStream_t s) {
    bf16emu::silu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(g, u, h, n);
    return cudaGetLastError();
}
inline cudaError_t scale_parts_bf16(const float* part, const float* w, float* p, int n, int k, cudaStream_t s) {
    bf16emu::scale_parts_kernel<<<(n + 255) / 256, 256, 0, s>>>(part, w, p, n, k);
    return cudaGetLastError();
}
inline cudaError_t shared_scale_bf16(const float* gl, const float* down, float* p, int n, cudaStream_t s) {
    bf16emu::shared_scale_kernel<<<(n + 255) / 256, 256, 0, s>>>(gl, down, p, n);
    return cudaGetLastError();
}
inline cudaError_t silu_bf16(const float* g, float* h, int n, cudaStream_t s) {
    bf16emu::silu_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(g, h, n);
    return cudaGetLastError();
}
inline cudaError_t mul_bf16(float* x, const float* y, int n, cudaStream_t s) {
    bf16emu::mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
    return cudaGetLastError();
}
inline cudaError_t mul_row_bf16(float* x, const float* w, int cols, int n, cudaStream_t s) {
    bf16emu::mul_row_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, w, cols, n);
    return cudaGetLastError();
}
inline cudaError_t fill_f32(float* x, float v, int n, cudaStream_t s) {
    bf16emu::fill_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, v, n);
    return cudaGetLastError();
}
#endif
}  // namespace qwen35
}  // namespace baloon
