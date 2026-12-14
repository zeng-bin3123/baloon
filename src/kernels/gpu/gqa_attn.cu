// gqa_attn.cu - device kernels of the gated grouped-query full attention of the hybrid checkpoint's full-attention layers.
//   split_q_gate_kernel : q_proj output [T][NH][2*HD] (per head: query HD | output gate HD) -> q [T][NH][HD], gate [T][NH][HD]
//   gqa_attn_kernel     : for window token t at position p0+t and query head h, softmax(q.K^T * scale) over cached positions
//                         0..p0+t of kv head h / (NH / NKV), times V, times sigmoid(gate) -> out [T][NH][HD]
// The K/V cache is f32 [position][NKV][HD]. Reductions use shared memory only, so the kernels do not depend on the
// wave width (64 lanes on ivcore, 32 on other targets).
#include <cuda_runtime.h>
#include <cstdint>

#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {

constexpr int kAttnThreads = 256;

__global__ void split_q_gate_kernel(const float* __restrict__ raw, float* __restrict__ q, float* __restrict__ gate, int nh,
                                    int hd, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // index into q / gate: (t * nh + h) * hd + d
    if (i >= n) return;
    const long long th = i / hd;
    const int d = (int)(i - th * hd);
    const float* src = raw + th * 2 * hd;
    q[i] = src[d];
    gate[i] = src[hd + d];
}

// block (h, t); blockDim = kAttnThreads; dynamic shared memory: (p0 + T) floats of scores.
__global__ void __launch_bounds__(kAttnThreads)
gqa_attn_kernel(const float* __restrict__ q, const float* __restrict__ gate, const float* __restrict__ kc,
                const float* __restrict__ vc, float* __restrict__ out, int nh, int nkv, int hd, int p0, float scale) {
    extern __shared__ float sc[];
    __shared__ float red[kAttnThreads];
    __shared__ float qs[512];
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int kvh = h / (nh / nkv);
    const int len = p0 + t + 1;                       // causal: cached positions 0..p0+t
    const long long row = (long long)t * nh + h;
    for (int d = tid; d < hd; d += kAttnThreads) qs[d] = q[row * hd + d];
    __syncthreads();
    // scores and their max
    float mx = -3.0e38f;
    for (int s = tid; s < len; s += kAttnThreads) {
        const float* k = kc + ((long long)s * nkv + kvh) * hd;
        float a = 0.f;
        for (int d = 0; d < hd; ++d) a += qs[d] * k[d];
        a *= scale;
        sc[s] = a;
        mx = fmaxf(mx, a);
    }
    red[tid] = mx;
    __syncthreads();
    for (int w = kAttnThreads / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] = fmaxf(red[tid], red[tid + w]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    // exponentials and their sum
    float sm = 0.f;
    for (int s = tid; s < len; s += kAttnThreads) {
        const float e = expf(sc[s] - mx);
        sc[s] = e;
        sm += e;
    }
    red[tid] = sm;
    __syncthreads();
    for (int w = kAttnThreads / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    // weighted sum of V, gated by sigmoid(gate)
    for (int d = tid; d < hd; d += kAttnThreads) {
        float acc = 0.f;
        for (int s = 0; s < len; ++s) acc += sc[s] * vc[((long long)s * nkv + kvh) * hd + d];
        const float g = gate[row * hd + d];
        out[row * hd + d] = acc * inv / (1.f + expf(-g));
    }
}

}  // namespace

cudaError_t split_q_gate(const float* raw, float* q, float* gate, int n_tok, int n_head, int head_dim, cudaStream_t s) {
    if (!raw || !q || !gate || n_tok < 1 || n_head < 1 || head_dim < 1) return cudaErrorInvalidValue;
    const long long n = (long long)n_tok * n_head * head_dim;
    split_q_gate_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(raw, q, gate, n_head, head_dim, n);
    return cudaGetLastError();
}

cudaError_t gqa_attn(const float* q, const float* gate, const float* k_cache, const float* v_cache, float* out, int n_tok,
                     int p0, int n_head, int n_kv_head, int head_dim, float scale, cudaStream_t s) {
    if (!q || !gate || !k_cache || !v_cache || !out || n_tok < 1 || p0 < 0) return cudaErrorInvalidValue;
    if (n_head < 1 || n_kv_head < 1 || n_head % n_kv_head != 0 || head_dim < 1 || head_dim > 512) return cudaErrorInvalidValue;
    const size_t smem = sizeof(float) * (size_t)(p0 + n_tok);
    if (smem > 48 * 1024) return cudaErrorInvalidValue;   // 12288 positions; the driver caps prompt + gen at 8192
    gqa_attn_kernel<<<dim3(n_head, n_tok), kAttnThreads, smem, s>>>(q, gate, k_cache, v_cache, out, n_head, n_kv_head,
                                                                    head_dim, p0, scale);
    return cudaGetLastError();
}

}  // namespace kg
}  // namespace baloon

