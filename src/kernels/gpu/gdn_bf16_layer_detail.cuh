// gdn_bf16_layer_detail.cuh — included inside namespace baloon::kg by gdn_bf16_layer.cu (only there).
// Defines no kernel: the conv step runs pcd027bc02f's gdn_conv_kernel (gdn_core.cu, kg::gdn_conv_step) on widened weights.
// Declares the BF16 widening helper (bf16_widen, per device/stream/slot scratch) defined in gdn_bf16_layer.cu.
// gdn_layer.cu does not include it.

namespace gdn_bf16_detail {
enum Slot : int { kConvW = 0, kNormW = 1, kALog = 2, kDtBias = 3, kZeros = 4, kLayerWs = 5, kResidOut = 6, kOgBf16 = 7, kSlots };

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
