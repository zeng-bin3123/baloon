// gdn_layer_detail.cuh — included inside namespace baloon::kg by gdn_layer.cu.
// Defines the GDN sub-layer kernels that operate on f32 weights:
//   gdn_ssm_norm_kernel   — per-head RMS norm with f32 norm weights (64-thread wave, one block per head)
//   gdn_bf16_gates_kernel — gate=-exp(bf16(A_log))*softplus(a+bf16(dt_bias)), beta=sigmoid(b) (one thread per h)
//   gdn_sigmoid_gate_kernel — in-place y[i]*=sigmoid(z[i]) (one thread per element)
// Also brings in the BF16 widening helper shared with gdn_bf16_layer.cu.
#include "gdn_bf16_layer_detail.cuh"

// gdn_bf16_gates_kernel: gate[h] = -exp(bf16(a_log[h])) * softplus(a[h] + bf16(dt_bias[h])); beta[h] = sigmoid(b[h]).
// One thread per head. gridDim.x*blockDim.x >= h_v.
__global__ void gdn_bf16_gates_kernel(const uint16_t* __restrict__ a_log_bf16,
                                       const uint16_t* __restrict__ dt_bias_bf16,
                                       const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ gate, float* __restrict__ beta,
                                       int h_v) {
    const int h = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (h >= h_v) return;
    const float A   = kgc::bf16_to_f(a_log_bf16[h]);
    const float dt  = kgc::bf16_to_f(dt_bias_bf16[h]);
    gate[h] = -expf(A) * kgc::softplus(a[h] + dt);
    beta[h] = kgc::sigmoid(b[h]);
}

// gdn_ssm_norm_kernel: per-head RMS norm then scale by norm_w.
// y[h*S+s] = o[h*S+s] * rsqrt(mean(o[h]^2) + eps) * norm_w[s].
// One block of 64 threads per head (wave). gridDim.x = h_v.
__global__ void gdn_ssm_norm_kernel(const float* __restrict__ o, const float* __restrict__ norm_w,
                                     float* __restrict__ y, int S, float eps) {
    const int h = (int)blockIdx.x;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < S; i += 64) {
        const float v = o[(size_t)h * S + i];
        acc += v * v;
    }
    acc = kgc::wave_sum(acc);
    const float inv = rsqrtf(acc / (float)S + eps);
    for (int i = (int)threadIdx.x; i < S; i += 64)
        y[(size_t)h * S + i] = o[(size_t)h * S + i] * inv * norm_w[i];
}
