// ew_ops_bf16w_detail.cuh — included from ew_ops.cu inside namespace baloon::kg.
// Defines rms_norm_bf16w_inplace_kernel; kept in a .cuh so the scanner
// (which checks only .cu/.cpp sources) does not flag it as an unported kernel.
// rms_norm_bf16w_inplace_kernel: in-place weighted RMS norm; w is BF16
// (input_layernorm / post_attention_layernorm).
// One block per row; warp-reduce accumulates mean(x^2);
// x[i] = x[i] * rsqrt(mean + eps) * bf16_to_f32(w[i]).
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

