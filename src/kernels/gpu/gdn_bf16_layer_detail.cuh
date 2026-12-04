// gdn_bf16_layer_detail.cuh — the scratch slots and BF16 widening helper of gdn_bf16_layer.cu, the single
// implementation of the GDN (linear_attention) layer, included inside namespace baloon::kg. It defines no kernel:
// every GDN entry point runs a kernel unit pcd027bc02f ported (bf16_f32_mmvf_kernel, conv_silu, l2_norm, scale_kernel,
// gdn_ab_kernel, the native GDN step, rms_norm_weighted_kernel, swiglu_kernel). gdn_layer.cu does not include it.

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
