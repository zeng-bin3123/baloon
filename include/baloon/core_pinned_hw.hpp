// core_pinned_hw.hpp - the page-locked host arena the 33.97 GB of expert weights live in (PinnedExpertArena theory):
// its page backing (2 MiB pages first: 33.97 GB at 4 KiB pages is ~8.3 million TLB entries, at 2 MiB 512x fewer), the
// per-slice CUDA registration fallback, the parallel loader with per-layer FNV-1a checksums, and the expert-stream
// bandwidth model that decides what the VRAM hit rate is worth.
#pragma once
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#else
#include <cstddef>
using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
static inline cudaError_t cudaMalloc(void**, std::size_t) { return cudaSuccess; }
static inline cudaError_t cudaFree(void*) { return cudaSuccess; }
static inline cudaError_t cudaMemcpyAsync(void*, const void*, std::size_t, int, cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaStreamCreate(cudaStream_t*) { return cudaSuccess; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaHostRegister(void*, std::size_t, unsigned) { return cudaSuccess; }
static inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
enum { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaHostRegisterDefault = 0 };
#endif
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace baloon {
namespace hw {

// The reference seed is the standard FNV offset basis with its last digit dropped: deterministic and fine for
// self-comparison, but not the standard FNV-1a-64 value (kStdFnvBasis gives that).
constexpr uint64_t kRefFnvSeed = 1469598103934665603ull;
constexpr uint64_t kStdFnvBasis = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed = kRefFnvSeed);
// parts+1 boundaries splitting [0, total) into parts chunks whose sizes differ by at most one: every offset in exactly one.
std::vector<uint64_t> uniform_bounds(uint64_t total, uint64_t parts);
// The chunk of uniform_bounds(total, parts) that holds `off` (off < total).
uint64_t chunk_of(uint64_t off, uint64_t total, uint64_t parts);
int clear_error();

// How the arena's pages are backed. The normal-page fallback is reported (fallback_reason), never silent.
enum class PageBacking { LargePages, NormalPages, PinnedByCuda };
const char* page_backing_name(PageBacking b);

class PinnedArena {
public:
    PinnedArena();
    ~PinnedArena();
    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;
    // Maps `bytes` (>0) of zeroed memory: 2 MiB pages first, normal pages as the reported fallback, cudaHostAlloc last.
    // Mapped memory is then registered with CUDA: whole when that works, otherwise in `slice`-sized pieces from the start
    // (slice 0 or >= bytes means one slice; rounded down to a 4096 multiple, minimum 4096); registration stops at the first
    // failure and everything past the registered prefix is mlock'ed. Returns false only if no memory could be obtained.
    bool reserve(uint64_t bytes, uint64_t slice = 0);
    void release();
    bool reserved() const { return p_ != nullptr; }
    uint8_t* data() const { return p_; }
    uint64_t bytes() const { return bytes_; }
    PageBacking backing() const { return backing_; }
    const std::string& fallback_reason() const { return fallback_; }      // empty when 2 MiB pages were obtained
    uint64_t slice_bytes() const { return slice_; }
    uint64_t registered_bytes() const { return registered_; }                 // prefix [0, registered)
    uint64_t locked_begin() const { return registered_; }                     // locked range = [registered, bytes)
    uint64_t locked_bytes() const { return bytes_ - registered_; }
    bool locked_ok() const { return locked_ok_; }                              // mlock of the tail succeeded (or tail empty)
    // A copy of [off, off+n) can DMA straight from the arena when it stays inside one registered slice.
    bool dma_direct(uint64_t off, uint64_t n) const;
private:
    uint8_t* p_ = nullptr;
    uint64_t bytes_ = 0, map_bytes_ = 0, registered_ = 0, slice_ = 0;
    PageBacking backing_ = PageBacking::NormalPages;
    bool cuda_alloc_ = false, locked_ok_ = true;
    std::string fallback_;
};

using Reader = std::function<bool(uint64_t off, uint64_t n, uint8_t* dst)>;
// Opens one reader (its own file handle) for one loader thread.
using ReaderFactory = std::function<Reader()>;

struct LoadStats {
    bool ok = true;
    uint64_t bytes = 0, reads = 0;
    int64_t ns = 0;                            // wall time of the load
    std::vector<uint64_t> layer_checksums;     // FNV-1a per layer (load_experts) or per range (load_experts_ranges)
    std::vector<uint32_t> claimed_by;          // the loader thread whose chunk held each layer (load_experts)
    double gib_per_second() const { return ns > 0 ? (double)bytes / (1024.0 * 1024.0 * 1024.0) / ((double)ns * 1e-9) : 0.0; }
    // The first layer whose checksum differs from `expected`, so a bad read names its layer; -1 when all agree.
    int64_t first_bad_layer(const std::vector<uint64_t>& expected) const;
};
// The layers are split among `workers` threads with uniform_bounds; each thread opens its own reader.
LoadStats load_experts(PinnedArena& a, const ReaderFactory& open, uint64_t layers, uint64_t bpl, uint64_t blob, uint64_t chunk,
                       unsigned workers = 1);
// Single-handle form: `rd` must then be callable from several threads.
LoadStats load_experts(PinnedArena& a, const Reader& rd, uint64_t layers, uint64_t bpl, uint64_t blob, uint64_t chunk,
                       unsigned workers = 1);
LoadStats load_experts_ranges(PinnedArena& a, const Reader& rd, const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                              uint64_t chunk);

// Per token only the misses cross the bus: (1 - h) x 663.6 MB of expert weights.
constexpr double kExpertBytesPerToken = 663.6e6;
constexpr double miss_bytes(double hit_rate) { return (1.0 - hit_rate) * kExpertBytesPerToken; }

struct StreamStats {
    bool ok = true;
    uint64_t bytes = 0, passes = 0, transfers = 0;
    double ms = 0, gbps = 0;
    double gib_per_second() const { return ms > 0 ? (double)bytes / (1024.0 * 1024.0 * 1024.0) / (ms * 1e-3) : 0.0; }
};
// Copies the arena's whole chunks, `passes` times, in chunk-sized transfers into the same reused `chunk`-byte destination.
StreamStats stream_bandwidth(PinnedArena& a, void* dst, uint64_t chunk, uint64_t passes, cudaStream_t stream = nullptr);
bool device_chunk_hashes(const void* dev, uint64_t bytes, uint64_t chunk, std::vector<uint64_t>& out, uint64_t seed = kRefFnvSeed,
                         cudaStream_t stream = nullptr);

}  // namespace hw
}  // namespace baloon
