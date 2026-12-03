// qsa_bf16_layer_detail.cuh — included from qsa_bf16_layer.cu inside namespace baloon::kg::{}.
// Device code of the gated full-attention sub-layer (layers i%4 == 3 and the MTP layer) that
// keeps a kernel of its own. Each kernel ports a pcd027bc02f kernel (see that unit's port map):
//   qsa_bf16_qk_norm_kernel -> src/kernels/cuda/native_gr_norm.cu weighted_rms_norm
//   qsa_mrope_step_kernel   -> src/kernels/cuda/rope.cu           rope_neox_kernel
// These two are the only kernels here: the KV append runs the ported qsa_step::kv_append_qsa.

// ---- qsa_bf16_qk_norm_kernel (q_norm / k_norm) ---------------------------------------------
// One block per head, blockDim.x == 256. Qwen3.5-MoE stores the norm weight zero-centred, so
// x[h*head_dim + d] <- x * rsqrt(mean(x[h]^2) + eps) * (1 + bf16(w_bf16[d])), eps = 1e-6, head_dim 256.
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
        xh[i] = xh[i] * inv * (1.0f + kgc::bf16_to_f(w_bf16[i]));
}

// ---- qsa_mrope_step_kernel (partial NeoX RoPE for one decode token) ---------------------------
// One block per head, one thread per frequency i < rot/2 (rot = 64 = head_dim * 0.25, so 32 pairs).
// NeoX rotate-half: dim i pairs with dim i + rot/2; dims at or above rot are left untouched.
// angle = pos * theta^(-2i/rot), theta = 1e7. Interleaved mRoPE, sections [11,11,10]: frequency i
// with i%3 == 1 and i < 33 takes pos3[1] (height), i%3 == 2 and i < 30 takes pos3[2] (width), every
// other one pos3[0] (time). For text all three carry the same position, which is plain RoPE.
__global__ void qsa_mrope_step_kernel(float* __restrict__ x, const int* __restrict__ pos3,
                                      int n_heads, int head_dim, int rot, float theta) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half = rot / 2;
    if (h >= n_heads || i >= half) return;
    const int sec_h = 11, sec_w = 10;
    int axis = 0;
    if (i % 3 == 1 && i < 3 * sec_h) axis = 1;
    else if (i % 3 == 2 && i < 3 * sec_w) axis = 2;
    const float pos = (float)pos3[axis];
    const float inv_freq = powf(theta, -2.0f * (float)i / (float)rot);
    float sn, c;
    sincosf(pos * inv_freq, &sn, &c);
    float* xh = x + (size_t)h * head_dim;
    const float a = xh[i], b = xh[i + half];
    xh[i]        = a * c - b * sn;
    xh[i + half] = a * sn + b * c;
}
