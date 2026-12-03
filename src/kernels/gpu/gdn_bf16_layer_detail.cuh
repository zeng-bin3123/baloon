// gdn_bf16_layer_detail.cuh — included inside namespace baloon::kg by gdn_bf16_layer.cu and (through gdn_layer_detail.cuh)
// gdn_layer.cu. Host declarations only, so an including source needs no standard header opened at file scope.
// bf16_widen: widens a BF16 weight vector to f32 on the device with pcd027bc02f's bf16_f32_mmvf_kernel
// (kg::bf16_gemv_fp32_mmvf), read as an [n x 1] matrix times the 1-vector {1.0f}: y[r] = bf16(w[r]) * 1.0f + 0.0f,
// the exact widening. Each (device, stream, slot) owns its own grow-only f32 buffer.
// Defined once, in gdn_bf16_layer.cu.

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
