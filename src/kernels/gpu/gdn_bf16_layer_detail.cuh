// gdn_bf16_layer_detail.cuh — included inside namespace baloon::kg by gdn_bf16_layer.cu, and by no other source: it
// defines kernels, whose device stubs are external symbols even when declared static (clang-16, ivcore10), so a second
// including translation unit would make the link see them twice.
// BF16-weight GDN kernels, and the reference kernel of unit pcd027bc02f each one ports:
//   gdn_bf16_conv_step_kernel -> gdn_conv_kernel      causal depthwise conv1d step, linear_attn.conv1d.weight [C,1,dc]
//                                                      read as BF16; one thread per channel
//   gdn_ssm_norm_bf16w_kernel -> gdn_out_norm_kernel  per-head RMSNorm with linear_attn.norm.weight [S] read as BF16
//                                                      (plain w); one 64-lane wave per head
// Also declares the BF16 widening helper (bf16_widen, per device/stream/slot scratch) defined in gdn_bf16_layer.cu.

// out[c] = sum_{i<dc-1} bf16(w[c,i]) * state[c,i] + bf16(w[c,dc-1]) * x[c]; state shifts left and takes x[c].
// gridDim.x * blockDim.x >= C.
__global__ void gdn_bf16_conv_step_kernel(const uint16_t* __restrict__ w, float* __restrict__ state,
                                                 const float* __restrict__ x, float* __restrict__ out, int C, int dc) {
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (c >= C) return;
    float* st = state + (size_t)c * (dc - 1);
    const uint16_t* wc = w + (size_t)c * dc;
    float acc = 0.f;
    for (int i = 0; i < dc - 1; ++i) acc += st[i] * kgc::bf16_to_f(wc[i]);
    acc += x[c] * kgc::bf16_to_f(wc[dc - 1]);
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
    st[dc - 2] = x[c];
}

// y[h*S+s] = o[h*S+s] * rsqrt(mean_s o[h]^2 + eps) * bf16(norm_w[s]). gridDim.x = h_v, blockDim.x = 64.
__global__ void gdn_ssm_norm_bf16w_kernel(const float* __restrict__ o, const uint16_t* __restrict__ norm_w,
                                                 float* __restrict__ y, int S, float eps) {
    const size_t base = (size_t)blockIdx.x * S;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < S; i += kgc::kWave) {
        const float v = o[base + i];
        acc += v * v;
    }
    const float inv = rsqrtf(kgc::wave_sum(acc) / (float)S + eps);
    for (int i = (int)threadIdx.x; i < S; i += kgc::kWave) y[base + i] = o[base + i] * inv * kgc::bf16_to_f(norm_w[i]);
}

namespace gdn_bf16_detail {
enum Slot : int { kConvW = 0, kNormW = 1, kALog = 2, kDtBias = 3, kZeros = 4, kLayerWs = 5, kSlots };

// {1.0f} on the current device; nullptr when it cannot be allocated.
const float* device_one();
// n floats owned by (current device, s, slot). A grown buffer replaces the old one only after the stream drained it.
// `fresh` is set when the buffer was (re)allocated.
float* reserve(int slot, size_t n, cudaStream_t s, bool* fresh = nullptr);
// n zero floats owned by (current device, s): zero-filled whenever (re)allocated and never written.
const float* zeros(size_t n, cudaStream_t s);
}  // namespace gdn_bf16_detail

// *out = f32 copy of the n BF16 values at w, in the (device, s, slot) buffer.
cudaError_t bf16_widen(const uint16_t* w, size_t n, int slot, const float** out, cudaStream_t s);
