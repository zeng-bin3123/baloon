// pinned.cu - implementation of core_pinned_hw.hpp (real page-locked arena + parallel checksummed expert load).
#include "baloon/core_pinned_hw.hpp"

#include <sys/mman.h>

#include <cerrno>
#include <cstdio>
#include <string>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)   // MAP_HUGE_SHIFT(26) | log2(2 MiB)
#endif

// Plain, unmangled symbol name `fnv1a_chunks_kernel` (global scope, C linkage) so tools can recognise the launch.
extern "C" __global__ void fnv1a_chunks_kernel(const uint8_t* d, uint64_t chunk, uint64_t nchunks, uint64_t seed, uint64_t* out) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nchunks) return;
    const uint8_t* p = d + i * chunk;
    uint64_t h = seed;
    for (uint64_t j = 0; j < chunk; ++j) { h ^= p[j]; h *= 1099511628211ull; }
    out[i] = h;
}

namespace baloon {
namespace hw {

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed) {
    uint64_t h = seed;
    for (uint64_t i = 0; i < n; ++i) { h ^= p[i]; h *= kFnvPrime; }
    return h;
}

std::vector<uint64_t> uniform_bounds(uint64_t total, uint64_t parts) {
    std::vector<uint64_t> b;
    if (parts == 0) return b;
    b.reserve((size_t)parts + 1);
    const uint64_t q = total / parts, r = total % parts;
    uint64_t at = 0; b.push_back(0);
    for (uint64_t i = 0; i < parts; ++i) { at += q + (i < r ? 1 : 0); b.push_back(at); }
    return b;
}

uint64_t chunk_of(uint64_t off, uint64_t total, uint64_t parts) {
    // The first r chunks hold q+1 offsets, the rest q (q = total/parts, r = total%parts).
    const uint64_t q = total / parts, r = total % parts, big = r * (q + 1);
    return off < big ? off / (q + 1) : r + (off - big) / q;
}

int clear_error() {
    int n = 0;
    while (cudaGetLastError() != cudaSuccess && n < 16) ++n;
    return n;
}

const char* page_backing_name(PageBacking b) {
    switch (b) {
        case PageBacking::LargePages: return "2 MiB pages";
        case PageBacking::NormalPages: return "4 KiB pages";
        case PageBacking::PinnedByCuda: return "cudaHostAlloc";
    }
    return "?";
}

PinnedArena::PinnedArena() {}

bool PinnedArena::reserve(uint64_t bytes, uint64_t slice) {
    release();
    if (bytes == 0 || bytes > (uint64_t)SIZE_MAX / 2) return false;
    const uint64_t huge = 2ull << 20, page = 4096;
    void* m = MAP_FAILED; uint64_t mapped = 0;
    const uint64_t hb = (bytes + huge - 1) / huge * huge;
    m = mmap(nullptr, (size_t)hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
    if (m != MAP_FAILED) { mapped = hb; backing_ = PageBacking::LargePages; fallback_.clear(); }
    else {
        const int err = errno;
        fallback_ = std::string("2 MiB pages unavailable (") + std::strerror(err) + "), using 4 KiB pages: ~" +
                    std::to_string(bytes / page) + " TLB entries instead of " + std::to_string(hb / huge);
        std::fprintf(stderr, "pinned arena: %s\n", fallback_.c_str());
        m = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m != MAP_FAILED) { mapped = bytes; backing_ = PageBacking::NormalPages; }
    }
    if (m == MAP_FAILED) {   // no mappable memory at all: let CUDA allocate pinned pages
        void* h = nullptr;
        if (cudaHostAlloc(&h, (size_t)bytes, cudaHostAllocDefault) != cudaSuccess || !h) { clear_error(); return false; }
        std::memset(h, 0, (size_t)bytes);
        fallback_ += "; mmap failed, memory pinned by cudaHostAlloc";
        p_ = (uint8_t*)h; bytes_ = bytes; map_bytes_ = 0; cuda_alloc_ = true; backing_ = PageBacking::PinnedByCuda;
        slice_ = bytes; registered_ = bytes; locked_ok_ = true;   // already page-locked and DMA-able as one piece
        return true;
    }
    p_ = (uint8_t*)m; bytes_ = bytes; map_bytes_ = mapped;
    if (slice == 0 || slice >= bytes) slice = bytes;
    else { slice = slice / page * page; if (slice < page) slice = page; }
    registered_ = 0;
    // The whole arena first; when it cannot be registered as one piece it is registered in slices from the start.
    if (slice == bytes || cudaHostRegister(p_, (size_t)bytes, cudaHostRegisterDefault) != cudaSuccess) {
        clear_error();
        if (slice == bytes && cudaHostRegister(p_, (size_t)bytes, cudaHostRegisterDefault) == cudaSuccess) registered_ = bytes;
        else {
            clear_error();
            const uint64_t nslices = bytes / slice;   // whole slices only; the remainder (< slice) is the tail
            for (uint64_t i = 0; i < nslices; ++i) {
                if (cudaHostRegister(p_ + i * slice, (size_t)slice, cudaHostRegisterDefault) != cudaSuccess) { clear_error(); break; }
                registered_ = (i + 1) * slice;
            }
        }
    } else {
        registered_ = bytes; slice = bytes;
    }
    slice_ = slice;
    locked_ok_ = true;   // the unregistered tail (or everything) stays resident through mlock instead
    if (registered_ < bytes) locked_ok_ = (mlock(p_ + registered_, (size_t)(bytes - registered_)) == 0);
    return true;
}

bool PinnedArena::dma_direct(uint64_t off, uint64_t n) const {
    if (!p_ || n == 0 || slice_ == 0 || off > registered_ || n > registered_ - off) return false;
    return off / slice_ == (off + n - 1) / slice_;
}

void PinnedArena::release() {
    if (p_) {
        if (cuda_alloc_) cudaFreeHost(p_);
        else {
            if (registered_ == bytes_ && slice_ == bytes_) cudaHostUnregister(p_);
            else for (uint64_t i = 0, n = slice_ ? registered_ / slice_ : 0; i < n; ++i) cudaHostUnregister(p_ + i * slice_);
            if (registered_ < bytes_ && locked_ok_) munlock(p_ + registered_, (size_t)(bytes_ - registered_));
            munmap(p_, (size_t)map_bytes_);
        }
        clear_error();
    }
    p_ = nullptr; bytes_ = map_bytes_ = registered_ = slice_ = 0;
    backing_ = PageBacking::NormalPages; cuda_alloc_ = false; locked_ok_ = true; fallback_.clear();
}

PinnedArena::~PinnedArena() { release(); }

int64_t LoadStats::first_bad_layer(const std::vector<uint64_t>& expected) const {
    const size_t n = layer_checksums.size() < expected.size() ? layer_checksums.size() : expected.size();
    for (size_t i = 0; i < n; ++i)
        if (layer_checksums[i] != expected[i]) return (int64_t)i;
    return layer_checksums.size() == expected.size() ? -1 : (int64_t)n;
}

// Reads [off, off+n) into dst_off in `chunk` steps, folding the hash chunk by chunk (running value is the next seed).
static bool read_span(PinnedArena& a, const Reader& rd, uint64_t off, uint64_t n, uint64_t dst_off, uint64_t chunk,
                      uint64_t& h, uint64_t& bytes, uint64_t& reads) {
    if (chunk == 0 || dst_off > a.bytes() || n > a.bytes() - dst_off) return false;
    for (uint64_t pos = 0; pos < n;) {
        const uint64_t m = n - pos < chunk ? n - pos : chunk;
        uint8_t* d = a.data() + dst_off + pos;
        if (!rd(off + pos, m, d)) return false;
        h = fnv1a64(d, m, h); bytes += m; ++reads; pos += m;
    }
    return true;
}

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

LoadStats load_experts(PinnedArena& a, const ReaderFactory& open, uint64_t layers, uint64_t bpl, uint64_t blob, uint64_t chunk,
                       unsigned workers) {
    LoadStats st;
    if (bpl != 0 && blob > UINT64_MAX / bpl) { st.ok = false; return st; }
    const uint64_t lb = bpl * blob;
    if (lb != 0 && layers > UINT64_MAX / lb) { st.ok = false; return st; }
    st.layer_checksums.assign((size_t)layers, kRefFnvSeed);
    st.claimed_by.assign((size_t)layers, 0xFFFFFFFFu);
    if (workers == 0) workers = 1;
    if (layers && workers > layers) workers = (unsigned)layers;
    const std::vector<uint64_t> b = uniform_bounds(layers, workers);   // thread w loads layers [b[w], b[w+1])
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> tot_bytes{0}, tot_reads{0};
    const int64_t t0 = now_ns();
    auto work = [&](unsigned w) {
        const Reader rd = open();                                       // this thread's own handle
        if (!rd) { failed.store(true); return; }
        for (uint64_t L = b[w]; L < b[w + 1] && !failed.load(); ++L) {
            uint64_t h = kRefFnvSeed, nb = 0, nr = 0;
            if (!read_span(a, rd, L * lb, lb, L * lb, chunk, h, nb, nr)) { failed.store(true); return; }
            st.layer_checksums[(size_t)L] = h; st.claimed_by[(size_t)L] = w;
            tot_bytes += nb; tot_reads += nr;
        }
    };
    std::vector<std::thread> ts;
    for (unsigned w = 1; w < workers; ++w) ts.emplace_back(work, w);
    if (!b.empty()) work(0);
    for (auto& t : ts) t.join();
    st.ns = now_ns() - t0;
    st.ok = !failed.load();
    st.bytes = tot_bytes.load(); st.reads = tot_reads.load();
    return st;
}

LoadStats load_experts(PinnedArena& a, const Reader& rd, uint64_t layers, uint64_t bpl, uint64_t blob, uint64_t chunk,
                       unsigned workers) {
    return load_experts(a, [&rd]() { return rd; }, layers, bpl, blob, chunk, workers);
}

LoadStats load_experts_ranges(PinnedArena& a, const Reader& rd, const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                              uint64_t chunk) {
    LoadStats st; uint64_t dst = 0;
    const int64_t t0 = now_ns();
    for (auto& r : ranges) {
        uint64_t h = kRefFnvSeed;
        if (!read_span(a, rd, r.first, r.second, dst, chunk, h, st.bytes, st.reads)) { st.ok = false; break; }
        st.layer_checksums.push_back(h); dst += r.second;
    }
    st.ns = now_ns() - t0;
    return st;
}

StreamStats stream_bandwidth(PinnedArena& a, void* dst, uint64_t chunk, uint64_t passes, cudaStream_t stream) {
    StreamStats s;
    if (chunk == 0 || !dst || !a.data() || chunk > a.bytes()) { s.ok = false; return s; }
    const uint64_t moved = a.bytes() / chunk * chunk;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t p = 0; p < passes && s.ok; ++p) {
        for (uint64_t pos = 0; pos < moved; pos += chunk) {   // same total, chunk-sized transfers, one reused destination
            if (cudaMemcpyAsync(dst, a.data() + pos, (size_t)chunk, cudaMemcpyHostToDevice, stream) != cudaSuccess) { s.ok = false; break; }
            ++s.transfers;
        }
        if (s.ok) { s.bytes += moved; ++s.passes; }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { clear_error(); s.ok = false; }
    s.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    s.gbps = s.ms > 0 ? (double)s.bytes / (s.ms * 1e6) : 0.0;
    return s;
}

bool device_chunk_hashes(const void* dev, uint64_t bytes, uint64_t chunk, std::vector<uint64_t>& out, uint64_t seed,
                         cudaStream_t stream) {
    out.clear();
    if (!dev || chunk == 0) return false;
    const uint64_t n = bytes / chunk;
    if (n == 0) return true;
    uint64_t* d_out = nullptr;
    if (cudaMalloc((void**)&d_out, (size_t)(n * sizeof(uint64_t))) != cudaSuccess) { clear_error(); return false; }
    const unsigned threads = 64, blocks = (unsigned)((n + threads - 1) / threads);
    fnv1a_chunks_kernel<<<blocks, threads, 0, stream>>>((const uint8_t*)dev, chunk, n, seed, d_out);
    out.assign((size_t)n, 0);
    bool ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess &&
              cudaMemcpy(out.data(), d_out, (size_t)(n * sizeof(uint64_t)), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok) { clear_error(); out.clear(); }
    cudaFree(d_out);
    return ok;
}

}  // namespace hw
}  // namespace baloon
