// [unit u739c93b0c3] u739c_ple_bridge.cu — bridge definitions for native PLE postops port.
// Re-declares the 10 symbols from native_ple_postops.cu that the port table needs.
#include <cuda_runtime.h>
#include <cstdint>

namespace baloon {
namespace u739c_ple {

static constexpr int N = 2560;

struct Span { uint64_t addr; uint64_t bytes; };

bool validate(const Span& s, uint64_t align) {
    if (s.addr == 0 || s.bytes == 0) return false;
    if (s.addr % align != 0) return false;
    return s.addr + s.bytes > s.addr;
}

bool overlaps(const Span& a, const Span& b) {
    return a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes;
}

cudaError_t launch_check() { return cudaGetLastError(); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, m);
    return v;
}

__global__ void gate_kernel(const float* __restrict__ normed, const float* __restrict__ gate_w,
                            float* __restrict__ gate, int n) {
    int tid = threadIdx.x;
    int s = blockIdx.x;
    float acc = 0.f;
    for (int d = tid; d < n; d += blockDim.x)
        acc += normed[s * n + d] * gate_w[s * n + d];
    acc = warp_sum(acc);
    if (tid == 0) gate[s] = 1.0f / (1.0f + expf(-sqrtf(fabsf(acc))));
}

__global__ void broadcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                 float* __restrict__ gated, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    gated[i] = value[i % n] * gate[i / n];
}

__global__ void conv_residual_kernel(const float* __restrict__ normed, const uint16_t* __restrict__ conv_w,
                                     const float* __restrict__ history, const float* __restrict__ hidden,
                                     const float* __restrict__ gated, float* __restrict__ result, int nhist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    // 4-tap conv + silu + residual
    float sum = 0.f;
    for (int k = 0; k < 3; ++k) {
        uint32_t u = (uint32_t)conv_w[c * 4 + k] << 16;
        float w; memcpy(&w, &u, 4);
        sum += history[c * nhist + 3 * k] * w;
    }
    uint32_t u = (uint32_t)conv_w[c * 4 + 3] << 16;
    float w; memcpy(&w, &u, 4);
    sum += normed[c] * w;
    float conv = sum / (1.0f + expf(-sum));  // silu
    result[c] = hidden[c] + gated[c] + conv;
}

cudaError_t native_ple_postops(const float* normed, const float* gate_w, const uint16_t* conv_w,
                               const float* hidden, const float* value, float* gate_out,
                               float* gated_out, float* result, float* history,
                               int n, int hc, int nhist, cudaStream_t s) {
    gate_kernel<<<hc, 512, 0, s>>>(normed, gate_w, gate_out, n);
    int d = n * hc;
    broadcast_kernel<<<(d + 255) / 256, 256, 0, s>>>(value, gate_out, gated_out, n);
    conv_residual_kernel<<<(d + 255) / 256, 256, 0, s>>>(normed, conv_w, history, hidden, gated_out, result, nhist);
    return cudaGetLastError();
}

}  // namespace u739c_ple
}  // namespace baloon
