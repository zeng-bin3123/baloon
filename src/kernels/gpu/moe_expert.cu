// moe_expert.cu - routed experts of the MoE block: gate/up projection of every selected expert of every token in one launch.
//   gate_up_proj is bf16 [n_experts][2 * mi][hid]: rows 0..mi-1 of an expert are its gate rows, rows mi..2mi-1 its up rows
//   (not interleaved). For token t and slot k the expert is e = ids[t * topk + k], read on the device, so the selection never
//   travels to the host for this stage.
//   h[(t * topk + k) * mi + r] = bf16(silu(gate_r . x_t) * (up_r . x_t)); an id outside [0, n_experts) writes 0.
// Dot products accumulate in f32 over a shared-memory tree, so the kernel does not depend on the wave width.
#include <cuda_runtime.h>
#include <cstdint>

#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {

constexpr int kExpertThreads = 256;

__device__ __forceinline__ float bf16_f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ float round_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// grid (mi, topk, n_tok), block kExpertThreads
__global__ void __launch_bounds__(kExpertThreads)
expert_gate_up_kernel(const uint16_t* __restrict__ gu, const uint16_t* __restrict__ xbf, const int32_t* __restrict__ ids,
                      float* __restrict__ h, int mi, int hid, int topk, int n_experts) {
    __shared__ float rg[kExpertThreads], ru[kExpertThreads];
    const int r = blockIdx.x, k = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int e = ids[t * topk + k];
    float* dst = h + ((size_t)t * topk + k) * mi + r;
    if (e < 0 || e >= n_experts) {
        if (tid == 0) *dst = 0.f;
        return;
    }
    const uint16_t* wg = gu + ((size_t)e * 2 * mi + r) * hid;
    const uint16_t* wu = wg + (size_t)mi * hid;
    const uint16_t* x = xbf + (size_t)t * hid;
    float g = 0.f, u = 0.f;
    for (int i = tid; i < hid; i += kExpertThreads) {
        const float xi = bf16_f(x[i]);
        g += bf16_f(wg[i]) * xi;
        u += bf16_f(wu[i]) * xi;
    }
    rg[tid] = g; ru[tid] = u;
    __syncthreads();
    for (int w = kExpertThreads / 2; w > 0; w >>= 1) {
        if (tid < w) { rg[tid] += rg[tid + w]; ru[tid] += ru[tid + w]; }
        __syncthreads();
    }
    if (tid == 0) {
        const float gs = rg[0];
        *dst = round_bf16(gs / (1.0f + expf(-gs)) * ru[0]);
    }
}

}  // namespace

cudaError_t expert_gate_up(const uint16_t* gate_up, const uint16_t* xbf, const int32_t* ids, float* h, int n_tok, int topk,
                           int mi, int hid, int n_experts, cudaStream_t s) {
    if (!gate_up || !xbf || !ids || !h || n_tok < 1 || topk < 1 || mi < 1 || hid < 1 || n_experts < 1) return cudaErrorInvalidValue;
    expert_gate_up_kernel<<<dim3(mi, topk, n_tok), kExpertThreads, 0, s>>>(gate_up, xbf, ids, h, mi, hid, topk, n_experts);
    return cudaGetLastError();
}

}  // namespace kg
}  // namespace baloon

