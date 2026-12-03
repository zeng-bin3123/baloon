// ew_ops_bf16w_detail.cuh — included from ew_ops.cu inside namespace baloon::kg.
// rms_norm_bf16w_inplace_kernel: in-place weighted RMS norm with BF16 zero-centred weights.
// One block per row; wave-reduce accumulates sum(x^2);
// x[i] = x[i] * rsqrt(mean(x^2) + eps) * (1 + bf16_to_f32(w[i])).
//
// Applies the Qwen3.5-MoE zero-centred norm form (weights stored zero-centred; effective weight is 1 + w).
// This is the BF16-weight, in-place counterpart of rms_norm_weighted_kernel (f32 weights, out-of-place):
// both compute x * rsqrt(mean(x^2) + eps) * adjusted_weight where adjusted_weight is (1 + w) in both cases
// (rms_norm_weighted_kernel receives f32 weights that already carry the offset; this kernel adds it from BF16).
// Port map: src/kernels/cuda/elementwise.cu rms_norm_weighted_kernel → this file rms_norm_bf16w_inplace_kernel.
// Used by qsa_bf16_layer.cu for per-head q_norm / k_norm (self_attn.q_norm.weight, self_attn.k_norm.weight).

__global__ void rms_norm_bf16w_inplace_kernel(float* __restrict__ x,
                                               const uint16_t* __restrict__ w,
                                               int cols, float eps) {
    __shared__ float part[THREADS / 64];
    float* px = x + (size_t)blockIdx.x * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += px[i] * px[i];
    acc = kgc::wave_sum(acc);
    if ((threadIdx.x & 63) == 0) part[threadIdx.x >> 6] = acc;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 6); ++k) tot += part[k];
    const float inv = 1.0f / sqrtf(tot / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        px[i] = px[i] * inv * (1.0f + kgc::bf16_to_f(w[i]));
}
