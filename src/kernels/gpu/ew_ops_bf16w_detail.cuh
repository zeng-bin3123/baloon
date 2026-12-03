// ew_ops_bf16w_detail.cuh — included from ew_ops.cu inside namespace baloon::kg.
// rms_norm_bf16w_inplace_kernel: in-place weighted RMS norm with BF16 weights.
// One block per row; wave-reduce accumulates sum(x^2);
// x[i] = x[i] * rsqrt(mean + eps) * bf16_to_f32(w[i]).
//
// Status: no caller in the tree launches this kernel (only the rms_norm_bf16w_inplace wrapper in ew_ops.cu
// references it). It is NOT the same kernel as rms_norm_weighted_kernel (f32 weights, out-of-place) and it does
// not apply the zero-centred (1 + w) form the Qwen3.5 norms need, so it cannot be mapped to that kernel.
// It reads no routed-expert weights and covers no mlp.experts.* tensor group. Removing it needs the wrapper in
// ew_ops.cu and its declaration in include/baloon/kg_kernels.hpp removed in the same change.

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
        px[i] = px[i] * inv * kgc::bf16_to_f(w[i]);
}
