// qsa_bf16_layer_detail.cuh — included from qsa_bf16_layer.cu inside namespace baloon::kg::{}.
// Holds the device code of the QSA sub-layer entry points that still need a kernel of their own:
//   qsa_bf16_qk_norm_kernel  (Sentence 2, per-head RMS norm with a BF16 scale vector)
//   qsa_mrope_step_kernel    (Sentence 3, partial 3-axis mRoPE for one decode token)
// Both are listed in .einsteinOS/port/uintegration01529aaa82b9.tsv against the reference kernels
// of src/kernels/cuda/qsa.cu they port. Sentence 4's append is not defined here: qsa_kv_cache_step
// launches the ported qsa_step::kv_append_qsa instead.

// ---- qsa_bf16_qk_norm_kernel ----------------------------------------------------------------
// One block per head. x[h*head_dim + d] <- x / sqrt(mean(x^2) + eps) * bf16_to_f(w_bf16[d]).
__global__ void qsa_bf16_qk_norm_kernel(float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
                                        int n_heads, int head_dim, float eps) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    float* xh = x + (size_t)h * head_dim;
    __shared__ float part[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) ss += xh[i] * xh[i];
    part[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(part[0] / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        xh[i] = xh[i] * inv * kgc::bf16_to_f(w_bf16[i]);
}

// ---- qsa_mrope_step_kernel -------------------------------------------------------------------
// One block per head, one thread per rotation pair p of the first `rot` dims. The mRoPE sections
// of the model are [11,11,10]: pairs below 11 take pos3[0], below 22 pos3[1], the rest pos3[2]
// (for a text-only run all three carry the same position). angle = pos * theta^(-2p/rot), and the
// pair (x[2p], x[2p+1]) is rotated by it; dims at or above `rot` are left untouched.
__global__ void qsa_mrope_step_kernel(float* __restrict__ x, const int* __restrict__ pos3,
                                      int n_heads, int head_dim, int rot, float theta) {
    const int h = blockIdx.x;
    const int p = threadIdx.x;
    const int n_pairs = rot / 2;
    if (h >= n_heads || p >= n_pairs) return;
    const int s0 = 11, s1 = 22;
    const int pos_val = (p < s0) ? pos3[0] : (p < s1) ? pos3[1] : pos3[2];
    const float inv_freq = __powf(theta, -2.f * (float)p / (float)rot);
    const float angle = (float)pos_val * inv_freq;
    float c, sv;
    __sincosf(angle, &sv, &c);
    float* xh = x + (size_t)h * head_dim;
    const float x0 = xh[2 * p], x1 = xh[2 * p + 1];
    xh[2 * p]     = x0 * c - x1 * sv;
    xh[2 * p + 1] = x0 * sv + x1 * c;
}
