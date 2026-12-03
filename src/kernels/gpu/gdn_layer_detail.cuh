// gdn_layer_detail.cuh — included inside namespace baloon::kg by gdn_layer.cu (only there).
// GDN sub-layer kernels on f32 activations, and the reference kernel of unit pcd027bc02f each one ports:
//   gdn_bf16_gates_kernel   -> gdn_gate_kernel      gate = -exp(bf16(A_log)) * softplus(a + bf16(dt_bias)),
//                                                    beta = sigmoid(b); one thread per value head
//   gdn_sigmoid_gate_kernel -> beta_sigmoid         y[i] *= sigmoid(z[i]), in place; one thread per element
//   gdn_ssm_norm_kernel     -> gdn_out_norm_kernel  per-head RMSNorm with plain f32 weights; one 64-lane wave per head
// It does not include gdn_bf16_layer_detail.cuh: that header defines kernels, and only gdn_bf16_layer.cu may compile
// them, or the link sees their device stubs twice. gdn_layer.cu uses nothing from it.

__global__ void gdn_bf16_gates_kernel(const uint16_t* __restrict__ a_log_bf16, const uint16_t* __restrict__ dt_bias_bf16,
                                      const float* __restrict__ a, const float* __restrict__ b,
                                      float* __restrict__ gate, float* __restrict__ beta, int h_v) {
    const int h = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (h >= h_v) return;
    const float A  = kgc::bf16_to_f(a_log_bf16[h]);
    const float dt = kgc::bf16_to_f(dt_bias_bf16[h]);
    gate[h] = -expf(A) * kgc::softplus(a[h] + dt);
    beta[h] = kgc::sigmoid(b[h]);
}

// gridDim.x * blockDim.x >= n.
__global__ void gdn_sigmoid_gate_kernel(float* __restrict__ y, const float* __restrict__ z, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= kgc::sigmoid(z[i]);
}

// y[h*S+s] = o[h*S+s] * rsqrt(mean_s o[h]^2 + eps) * norm_w[s]. gridDim.x = h_v, blockDim.x = 64.
__global__ void gdn_ssm_norm_kernel(const float* __restrict__ o, const float* __restrict__ norm_w,
                                    float* __restrict__ y, int S, float eps) {
    const size_t base = (size_t)blockIdx.x * S;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < S; i += kgc::kWave) {
        const float v = o[base + i];
        acc += v * v;
    }
    const float inv = rsqrtf(kgc::wave_sum(acc) / (float)S + eps);
    for (int i = (int)threadIdx.x; i < S; i += kgc::kWave) y[base + i] = o[base + i] * inv * norm_w[i];
}
