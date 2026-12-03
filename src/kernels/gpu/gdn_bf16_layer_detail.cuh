// gdn_bf16_layer_detail.cuh — included inside namespace baloon::kg by gdn_bf16_layer.cu and gdn_layer.cu. Host code only.
// bf16_widen: widens a BF16 weight vector to f32 on the device with pcd027bc02f's bf16_f32_mmvf_kernel
// (kg::bf16_gemv_fp32_mmvf), read as an [n x 1] matrix times the 1-vector {1.0f}: y[r] = bf16(w[r]) * 1.0f + 0.0f,
// the exact widening. Each (device, stream, slot) owns its own grow-only f32 buffer and its own {1.0f}, so launches on
// different streams or different devices never share a buffer; within one stream the launches are ordered.
// Needs <cstddef>, <map>, <mutex>, <tuple> included at file scope by the including source (this file is included inside
// a namespace, where a standard header must not be opened).

namespace gdn_bf16_detail {
enum Slot : int { kConvW = 0, kNormW = 1, kALog = 2, kDtBias = 3, kZeros = 4, kLayerWs = 5, kSlots };

struct Buf { float* p = nullptr; size_t cap = 0; };
using Key = std::tuple<int, cudaStream_t, int>;   // device, stream, slot

inline std::mutex& mu() { static std::mutex m; return m; }
inline std::map<Key, Buf>& bufs() { static std::map<Key, Buf> b; return b; }
inline std::map<int, float*>& ones() { static std::map<int, float*> o; return o; }

inline int current_device() { int d = 0; return cudaGetDevice(&d) == cudaSuccess ? d : -1; }

// {1.0f} on the current device.
inline const float* device_one() {
    const int dev = current_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu());
    float*& one = ones()[dev];
    if (!one) {
        float* d = nullptr;
        const float h = 1.0f;
        if (cudaMalloc(&d, sizeof(float)) != cudaSuccess) return nullptr;
        if (cudaMemcpy(d, &h, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return nullptr; }
        one = d;
    }
    return one;
}

// n floats owned by (current device, s, slot). A grown buffer replaces the old one only after the stream drained it.
// `fresh` is set when the buffer was (re)allocated.
inline float* reserve(int slot, size_t n, cudaStream_t s, bool* fresh = nullptr) {
    const int dev = current_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu());
    Buf& b = bufs()[Key(dev, s, slot)];
    if (fresh) *fresh = false;
    if (n > b.cap) {
        if (b.p) { if (cudaStreamSynchronize(s) != cudaSuccess) return nullptr; cudaFree(b.p); }
        b.p = nullptr; b.cap = 0;
        if (cudaMalloc(&b.p, n * sizeof(float)) != cudaSuccess) { b.p = nullptr; return nullptr; }
        b.cap = n;
        if (fresh) *fresh = true;
    }
    return b.p;
}

// n zero floats owned by (current device, s): the buffer is zero-filled whenever it is (re)allocated and never written.
inline const float* zeros(size_t n, cudaStream_t s) {
    bool fresh = false;
    float* z = reserve(kZeros, n, s, &fresh);
    if (z && fresh && cudaMemsetAsync(z, 0, n * sizeof(float), s) != cudaSuccess) return nullptr;
    return z;
}
}  // namespace gdn_bf16_detail

inline cudaError_t bf16_widen(const uint16_t* w, size_t n, int slot, const float** out, cudaStream_t s) {
    const float* one = gdn_bf16_detail::device_one();
    float* f = gdn_bf16_detail::reserve(slot, n, s);
    if (!one || !f) return cudaErrorMemoryAllocation;
    const cudaError_t e = bf16_gemv_fp32_mmvf(w, one, f, (long long)n, 1, s);
    if (e == cudaSuccess) *out = f;
    return e;
}
