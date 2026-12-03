// gdn_bf16_layer_detail.cuh — included inside namespace baloon::kg by gdn_bf16_layer.cu and (through gdn_layer_detail.cuh)
// gdn_layer.cu.
// Defines BF16-weight GDN kernels:
//   gdn_bf16_conv_step_kernel — causal depthwise conv1d step with BF16 weights; converts BF16 on-the-fly per channel
//   gdn_ssm_norm_bf16w_kernel — per-head RMS norm with BF16 norm weights (64-thread wave, one block per head)
// Also declares the BF16 widening helper (bf16_widen, per device/stream/slot scratch) defined in gdn_bf16_layer.cu.

// gdn_bf16_conv_step_kernel: causal depthwise conv1d, BF16 weights.
// out[c] = sum_{i<dc-1}(bf16(w[c,i])*state[c,i]) + bf16(w[c,dc-1])*x[c].
// State updated: shift left, push x[c]. One thread per channel. gridDim.x*blockDim.x >= C.
__global__ void gdn_bf16_conv_step_kernel(const uint16_t* __restrict__ w, float* __restrict__ state,
                                          const float* __restrict__ x, float* __restrict__ out,
                                          int C, int dc) {
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (c >= C) return;
    float* st = state + (size_t)c * (dc - 1);
    float acc = 0.f;
    for (int i = 0; i < dc - 1; ++i)
        acc += st[i] * kgc::bf16_to_f(w[(size_t)c * dc + i]);
    acc += x[c] * kgc::bf16_to_f(w[(size_t)c * dc + dc - 1]);
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
    st[dc - 2] = x[c];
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
