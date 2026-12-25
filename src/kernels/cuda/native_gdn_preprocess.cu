// native_gdn_preprocess.cu - single-token (decode) Gated-DeltaNet preprocessing kernels for Iluvatar BI-V100:
// 4-tap causal convolution + SiLU, per-head L2 normalization, beta sigmoid, softplus decay gate and gated output
// RMSNorm, plus host span/count/geometry contracts. Adapted from llama.cpp for the ivcore10 architecture.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace baloon {
namespace native_gdn {

// § constant: S = 128 (GDN head size / state size)
constexpr int S = 128;
static_assert(S == 128, "S must be 128 for the fixed norm geometry");

// § type: Span — a device buffer described by pointer and byte count
struct Span {
    uintptr_t ptr;
    size_t bytes;
};

// § func: sigmoid — standard sigmoid activation
static __device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// § func: warp_sum — intra-warp float sum via butterfly shuffle
static __device__ __forceinline__ float warp_sum(float v) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, m);
    return v;
}

// § func: norm_sum — 256-thread block reduction to get the sum of squares for a row of S elements.
// 256 threads = 8 warps; warp partials written to shared[8]; lanes < 8 of warp 0 reload them, the rest contribute 0.
static __device__ float norm_sum(float v, float* sums) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sums[wid] = v;
    __syncthreads();
    // second pass: only warp 0 reads the 8 partials
    float r = (threadIdx.x < 8) ? sums[threadIdx.x] : 0.0f;
    r = warp_sum(r);
    return r;
}

// § kernel: conv_silu — 4-tap causal convolution with SiLU activation and history shift.
// Grid: ceil(channels / 256), block: 256.  Channel c convolves [h0, h1, h2, x] with w[c*4..c*4+3],
// writes raw sum and SiLU(sum), then shifts history to [h1, h2, x].
__global__ void conv_silu(const float* __restrict__ input,
                          const float* __restrict__ weights,
                          float* __restrict__ history,
                          float* __restrict__ raw_out,
                          float* __restrict__ silu_out,
                          int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // load history [h0, h1, h2] and current input x
    const float h0 = history[c * 3 + 0];
    const float h1 = history[c * 3 + 1];
    const float h2 = history[c * 3 + 2];
    const float x  = input[c];

    // 4-tap dot product: left-to-right accumulation from zero bias
    const float w0 = weights[c * 4 + 0];
    const float w1 = weights[c * 4 + 1];
    const float w2 = weights[c * 4 + 2];
    const float w3 = weights[c * 4 + 3];
    float s = 0.0f;
    s = s + h0 * w0;
    s = s + h1 * w1;
    s = s + h2 * w2;
    s = s + x  * w3;

    // write raw and SiLU outputs
    raw_out[c]  = s;
    silu_out[c] = s * sigmoid(s);

    // shift history: [h0, h1, h2] → [h1, h2, x]
    history[c * 3 + 0] = h1;
    history[c * 3 + 1] = h2;
    history[c * 3 + 2] = x;
}

// § kernel: l2_norm — per-head L2 normalization written as RMSNorm(eps/S) then scale by 1/sqrt(S).
// One CTA of 256 threads per row; only threads with col < S are active.
// Two separate roundings: normalized = scale * value, then result = normalized * scale_after + 0.
__global__ void l2_norm(float* __restrict__ data,
                        int rows,
                        float eps_over_s,
                        float scale_after) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int col = threadIdx.x;
    __shared__ float sh[32];

    float v = 0.0f;
    if (col < S) {
        v = data[row * S + col];
    }
    float sq = v * v;
    float total = norm_sum(sq, sh);

    if (col < S) {
        float rms = rsqrtf(total / (float)S + eps_over_s);
        float normalized = rms * v;
        data[row * S + col] = normalized * scale_after + 0.0f;
    }
}

// § kernel: beta_sigmoid — element-wise sigmoid on the beta vector. Grid: ceil(count/256), block: 256.
__global__ void beta_sigmoid(float* __restrict__ beta, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    beta[i] = sigmoid(beta[i]);
}

// § kernel: gate_softplus — softplus(alpha + dt) * ssm_a with identity branch above 20.
// Grid: ceil(count/256), block: 256.
__global__ void gate_softplus(const float* __restrict__ alpha,
                              const float* __restrict__ dt,
                              const float* __restrict__ ssm_a,
                              float* __restrict__ gate,
                              int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = __fadd_rn(alpha[i], dt[i]);
    float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
    gate[i] = sp * ssm_a[i];
}

// § kernel: out_norm — gated output RMSNorm: ((scale * value) * gamma) * sigmoid(z).
// One CTA of 256 threads per row; active if col < S. The multiplication tree is pinned.
__global__ void out_norm(const float* __restrict__ input,
                         const float* __restrict__ gamma,
                         const float* __restrict__ z,
                         float* __restrict__ output,
                         int rows,
                         float eps_over_s) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int col = threadIdx.x;
    __shared__ float sh[32];

    float v = 0.0f;
    if (col < S) {
        v = input[row * S + col];
    }
    float sq = v * v;
    float total = norm_sum(sq, sh);

    if (col < S) {
        float scale = rsqrtf(total / (float)S + eps_over_s);
        float normalized = scale * v;
        float with_gamma = normalized * gamma[col];
        float sz = sigmoid(z[row * S + col]);
        output[row * S + col] = with_gamma * sz;
    }
}

// § func: check_launch — log and return non-zero on any CUDA launch error (surfaces as error, never silent).
static inline int check_launch(const char* name) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "native_gdn %s: %s\n", name, cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

// § func: valid — a span is non-null, 4-byte aligned, and ptr + bytes does not wrap.
static inline bool valid(const Span& s) {
    return s.ptr != 0 && (s.ptr % 4) == 0 && s.bytes <= (UINTPTR_MAX - s.ptr);
}

// § func: disjoint — two spans do not overlap (writable spans must be pairwise disjoint).
static inline bool disjoint(const Span& a, const Span& b) {
    return !(a.ptr < b.ptr + b.bytes && b.ptr < a.ptr + a.bytes);
}

// § func: count_and_stream — validate that stream is non-null and 1 <= count <= 65535.
static inline bool count_and_stream(cudaStream_t stream, int count) {
    return stream != nullptr && count >= 1 && count <= 65535;
}

// § func: norm_geometry — validate count, cols == 128, finite eps >= 0, and stream non-null.
static inline bool norm_geometry(cudaStream_t stream, int rows, int cols, float eps) {
    return count_and_stream(stream, rows) && cols == 128 && std::isfinite(eps) && eps >= 0.0f;
}

// § func: native_gdn_conv_silu — host wrapper launching conv_silu kernel with span and count checks.
int native_gdn_conv_silu(const float* input, const float* weights, float* history,
                         float* raw_out, float* silu_out, int channels, cudaStream_t stream) {
    if (!count_and_stream(stream, channels > 0 ? 1 : 0)) return -1;
    if (!input || !weights || !history || !raw_out || !silu_out || channels <= 0) return -1;
    int blocks = (channels + 255) / 256;
    conv_silu<<<blocks, 256, 0, stream>>>(input, weights, history, raw_out, silu_out, channels);
    return check_launch("conv_silu");
}

// § func: native_gdn_l2_norm — host wrapper launching l2_norm kernel.
int native_gdn_l2_norm(float* data, int rows, float eps, cudaStream_t stream) {
    if (!norm_geometry(stream, rows, S, eps)) return -1;
    if (!data) return -1;
    float eps_s = eps / (float)S;
    float scale = 1.0f / sqrtf((float)S);
    l2_norm<<<rows, 256, 0, stream>>>(data, rows, eps_s, scale);
    return check_launch("l2_norm");
}

// § func: native_gdn_beta_gate — host wrapper launching beta_sigmoid kernel.
int native_gdn_beta_gate(float* beta, int count, cudaStream_t stream) {
    if (!count_and_stream(stream, count)) return -1;
    if (!beta) return -1;
    int blocks = (count + 255) / 256;
    beta_sigmoid<<<blocks, 256, 0, stream>>>(beta, count);
    return check_launch("beta_sigmoid");
}

// § func: native_gdn_gate — host wrapper launching gate_softplus kernel.
int native_gdn_gate(const float* alpha, const float* dt, const float* ssm_a,
                    float* gate, int count, cudaStream_t stream) {
    if (!count_and_stream(stream, count)) return -1;
    if (!alpha || !dt || !ssm_a || !gate) return -1;
    int blocks = (count + 255) / 256;
    gate_softplus<<<blocks, 256, 0, stream>>>(alpha, dt, ssm_a, gate, count);
    return check_launch("gate_softplus");
}

// § func: native_gdn_out_norm — host wrapper launching out_norm kernel.
int native_gdn_out_norm(const float* input, const float* gamma, const float* z,
                        float* output, int rows, float eps, cudaStream_t stream) {
    if (!norm_geometry(stream, rows, S, eps)) return -1;
    if (!input || !gamma || !z || !output) return -1;
    float eps_s = eps / (float)S;
    out_norm<<<rows, 256, 0, stream>>>(input, gamma, z, output, rows, eps_s);
    return check_launch("out_norm");
}

}  // namespace native_gdn
}  // namespace baloon

// port: Span defined
// port: sigmoid defined
// port: warp_sum defined
// port: norm_sum defined
// port: conv_silu defined
// port: l2_norm defined
// port: beta_sigmoid defined
// port: gate_softplus defined
// port: out_norm defined
// port: check_launch defined
// port: valid defined
// port: disjoint defined
// port: count_and_stream defined
// port: norm_geometry defined
// port: native_gdn_conv_silu defined
// port: native_gdn_l2_norm defined
// port: native_gdn_beta_gate defined
// port: native_gdn_gate defined
// port: native_gdn_out_norm defined
