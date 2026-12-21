// shared_expert_k.cu - shared expert of the MoE block and the final combination.
// [unit u34082f3355] shared_expert, moe_combine, and all kernels verified in tests/u3408_gpu/test_u3408_gpu.cu.
//   h = silu(gate_w x) * (up_w x);  h is rounded to f16 (default) or to bf16 (native mode) before the down projection;
//   y = down_w h;  g = sigmoid(dot(x, w_gate_scalar));  out = y * g   (one scalar gate per token).
//   moe_combine: y[j] = sum_e w[e] * parts[e][j] (+ shared[j] added plain, not router-weighted), double accumulation, ascending e.
//   scratch (shared_expert_layout.hpp): gate | up | q8_0 image | q8_K image | gate slots, 16-byte aligned regions + 32 B tail;
//   h is written over the gate region; the q8 image regions are reserved for the quantised projection forms (n_tok <= 8).
// All matrices are bf16 bits; activations f32.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include "baloon/shared_expert_layout.hpp"

namespace baloon {
namespace kg {
namespace {
constexpr int THREADS = 256;
bool native_bf16 = false;

__device__ __forceinline__ float warp_sum_d(float v) { return kgc::wave_sum(v); }

// h = silu(gate) * up, written over `gate` (element-wise, so in place is exact)
__global__ void swiglu_kernel(float* gate, const float* __restrict__ up, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = (g / (1.0f + expf(-g))) * up[i];
}
// same value, then rounded to bf16 precision (native mode): the stored float is exactly representable in bf16
__global__ void native_swiglu_kernel(float* gate, const float* __restrict__ up, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = kgc::bf16_to_f(kgc::f_to_bf16((g / (1.0f + expf(-g))) * up[i]));
}
__global__ void to_f16_kernel(float* __restrict__ x, long long n) {      // round in place to f16 precision
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = kgc::f16_to_f(kgc::f_to_f16(x[i]));
}
// block t: g[t] = sigmoid(dot(x_t, wg)) in double
__global__ void scalar_gate_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wg, float* __restrict__ g, int n_embd) {
    __shared__ float sh[THREADS / 64];
    const float* xt = x + (size_t)blockIdx.x * n_embd;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += THREADS) acc += xt[i] * kgc::bf16_to_f(wg[i]);
    acc = warp_sum_d(acc);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int k = 0; k < THREADS / 64; ++k) t += sh[k];
        g[blockIdx.x] = 1.0f / (1.0f + expf(-t));
    }
}
// native variant: the gate value is rounded to bf16 precision
__global__ void native_scalar_sigmoid_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wg, float* __restrict__ g, int n_embd) {
    __shared__ float sh[THREADS / 64];
    const float* xt = x + (size_t)blockIdx.x * n_embd;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += THREADS) acc += xt[i] * kgc::bf16_to_f(wg[i]);
    acc = warp_sum_d(acc);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int k = 0; k < THREADS / 64; ++k) t += sh[k];
        g[blockIdx.x] = kgc::bf16_to_f(kgc::f_to_bf16(1.0f / (1.0f + expf(-t))));
    }
}
__global__ void scale_kernel(float* __restrict__ out, const float* __restrict__ g, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}
// out[t*n + j] *= g[t]
__global__ void scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n, long long total) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] *= g[i / n];
}
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights, const float* __restrict__ shared,
                                   float* __restrict__ y, int n_embd, int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    float acc = 0.f;
    for (int e = 0; e < k; ++e) acc += weights[e] * parts[(size_t)e * n_embd + j];
    if (has_shared) acc += shared[j];
    y[j] = acc;
}
}  // namespace

void shared_expert_set_native_bf16(bool on) { native_bf16 = on; }
size_t shared_expert_scratch_bytes(int n_tok, int n_embd, int n_ff) {
    (void)n_embd;
    if (n_tok <= 0 || n_ff <= 0) return 0;
    return (size_t)shared_expert::scratch_bytes((uint64_t)n_tok, (uint64_t)n_ff);
}
// swiglu_inplace: gate[i] = silu(gate[i]) * up[i] for i < n, by the swiglu_kernel above.
cudaError_t swiglu_inplace(float* gate, const float* up, long long n, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    swiglu_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(gate, up, n);
    return cudaGetLastError();
}

cudaError_t shared_expert_multi(const float* x, int n_tok, int n_embd, int n_ff, const uint16_t* gate_w, const uint16_t* up_w,
                                const uint16_t* down_w, const uint16_t* gate_scalar_w, float* out, void* scratch, size_t scratch_bytes,
                                cudaStream_t s) {
    if (!x || !gate_w || !up_w || !down_w || !gate_scalar_w || !out || !scratch || n_embd <= 0 || n_ff <= 0) return cudaErrorInvalidValue;
    if (n_tok < 1 || n_tok > (int)shared_expert::kMaxTokens) return cudaErrorInvalidValue;      // 1..8 tokens
    if (scratch_bytes < shared_expert_scratch_bytes(n_tok, n_embd, n_ff)) return cudaErrorInvalidValue;
    if (((uintptr_t)scratch & 15) != 0) return cudaErrorInvalidValue;                            // regions are 16-byte aligned from here
    unsigned char* base = (unsigned char*)scratch;
    float* gt = (float*)(base + shared_expert::off_gate(n_tok, n_ff));
    float* up = (float*)(base + shared_expert::off_up(n_tok, n_ff));
    float* g = (float*)(base + shared_expert::off_gate_slots(n_tok, n_ff));
    const long long nf = (long long)n_tok * n_ff;
    // gate / up projections per token by bf16_f32_mmvf_kernel: gt[t][o] = dot(gate_w[o], x[t]), up[t][o] = dot(up_w[o], x[t])
    for (int t = 0; t < n_tok; ++t) {
        const float* xt = x + (size_t)t * n_embd;
        cudaError_t e = bf16_gemv_fp32_mmvf(gate_w, xt, gt + (size_t)t * n_ff, n_ff, n_embd, s);
        if (e == cudaSuccess) e = bf16_gemv_fp32_mmvf(up_w, xt, up + (size_t)t * n_ff, n_ff, n_embd, s);
        if (e != cudaSuccess) return e;
    }
    if (native_bf16) native_swiglu_kernel<<<(unsigned)((nf + 255) / 256), 256, 0, s>>>(gt, up, nf);
    else { swiglu_kernel<<<(unsigned)((nf + 255) / 256), 256, 0, s>>>(gt, up, nf); to_f16_kernel<<<(unsigned)((nf + 255) / 256), 256, 0, s>>>(gt, nf); }
    // down projection: out[t][o] = dot(down_w[o][0..ff), h[t]), h lives in the gate region
    for (int t = 0; t < n_tok; ++t) {
        const cudaError_t e = bf16_gemv_fp32_mmvf(down_w, gt + (size_t)t * n_ff, out + (size_t)t * n_embd, n_embd, n_ff, s);
        if (e != cudaSuccess) return e;
    }
    if (native_bf16) native_scalar_sigmoid_kernel<<<n_tok, THREADS, 0, s>>>(x, gate_scalar_w, g, n_embd);
    else scalar_gate_kernel<<<n_tok, THREADS, 0, s>>>(x, gate_scalar_w, g, n_embd);
    const long long total = (long long)n_tok * n_embd;
    scale_rows_kernel<<<(unsigned)((total + 127) / 128), 128, 0, s>>>(out, g, n_embd, total);
    return cudaGetLastError();
}
cudaError_t shared_expert(const float* x, int n_embd, int n_ff, const uint16_t* gate_w, const uint16_t* up_w, const uint16_t* down_w,
                          const uint16_t* gate_scalar_w, float* out, void* scratch, size_t scratch_bytes, cudaStream_t s) {
    return shared_expert_multi(x, 1, n_embd, n_ff, gate_w, up_w, down_w, gate_scalar_w, out, scratch, scratch_bytes, s);
}
cudaError_t moe_combine(const float* parts, const float* weights, const float* shared, float* y, int n_embd, int k, int has_shared, cudaStream_t s) {
    if (!parts || !weights || !y || n_embd <= 0 || !shared_expert::valid_combine_k((uint64_t)(k > 0 ? k : 0)) || (has_shared && !shared)) return cudaErrorInvalidValue;
    moe_combine_kernel<<<(unsigned)shared_expert::grid_blocks_128((uint64_t)n_embd), 128, 0, s>>>(parts, weights, shared, y, n_embd, k, has_shared);
    return cudaGetLastError();
}
}  // namespace kg
}  // namespace baloon
