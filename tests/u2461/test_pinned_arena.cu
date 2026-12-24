// test_pinned_arena.cu - unit u24612d87cf, PinnedExpertArena theory on the GPU: page backing and its reported fallback,
// whole-then-slice registration and dma_direct, the threaded loader (own handle per thread, every offset in exactly one
// chunk, per-layer FNV-1a checksums naming a bad layer), the reference FNV seed, gib_per_second, miss bytes, and the
// stream into one reused destination. Exit 0 only if every check passes.
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#include "baloon/core_pinned_hw.hpp"
using namespace baloon::hw;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no GPU device\n"); return 2; }
    // FNV: the reference seed is the standard basis with its last digit dropped.
    CHECK(kRefFnvSeed * 10 + 7 == kStdFnvBasis);
    const uint8_t a = 'a';
    CHECK(fnv1a64(&a, 1, kStdFnvBasis) == 0xaf63dc4c8601ec8cull);   // standard FNV-1a-64("a")
    CHECK(fnv1a64(&a, 1) != fnv1a64(&a, 1, kStdFnvBasis));
    // uniform_bounds / chunk_of: every offset belongs to exactly one chunk.
    for (uint64_t total : {1ull, 7ull, 100ull, 4097ull}) for (uint64_t parts : {1ull, 3ull, 8ull}) {
        const auto b = uniform_bounds(total, parts);
        CHECK(b.size() == parts + 1 && b.front() == 0 && b.back() == total);
        for (uint64_t off = 0; off < total; ++off) {
            const uint64_t c = chunk_of(off, total, parts);
            CHECK(c < parts && b[c] <= off && off < b[c + 1]);
        }
    }
    // Arena: backing reported, registration covers a whole-slice prefix, tail locked.
    const uint64_t bytes = (8ull << 20) + 12345, slice = 1ull << 20;
    PinnedArena ar;
    CHECK(ar.reserve(bytes, slice) && ar.reserved() && ar.bytes() == bytes);
    std::printf("backing: %s%s%s\n", page_backing_name(ar.backing()), ar.fallback_reason().empty() ? "" : " - ", ar.fallback_reason().c_str());
    CHECK((ar.backing() == PageBacking::LargePages) == ar.fallback_reason().empty());
    CHECK(ar.registered_bytes() > 0 && ar.registered_bytes() % ar.slice_bytes() == 0);
    CHECK(ar.registered_bytes() + ar.locked_bytes() == bytes);
    // dma_direct: inside one registered slice yes; across a slice boundary or past the registered prefix no.
    const uint64_t sl = ar.slice_bytes();
    CHECK(ar.dma_direct(0, sl));
    CHECK(!ar.dma_direct(0, 0));
    if (sl < ar.registered_bytes()) CHECK(!ar.dma_direct(sl - 1, 2));
    CHECK(!ar.dma_direct(ar.registered_bytes(), 1) || ar.registered_bytes() == bytes);
    CHECK(!ar.dma_direct(0, bytes + 1));
    // Loader: 6 layers x 3 blobs x 4096 bytes over 4 threads, each thread with its own reader.
    const uint64_t L = 6, bpl = 3, blob = 4096, lb = bpl * blob;
    std::vector<uint8_t> src(L * lb);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(i * 2654435761u >> 13);
    std::atomic<int> opened{0}; std::mutex mu; std::set<std::thread::id> tids;
    ReaderFactory open = [&]() -> Reader {
        ++opened; { std::lock_guard<std::mutex> g(mu); tids.insert(std::this_thread::get_id()); }
        return [&](uint64_t off, uint64_t n, uint8_t* d) { if (off + n > src.size()) return false; std::memcpy(d, src.data() + off, n); return true; };
    };
    LoadStats st = load_experts(ar, open, L, bpl, blob, 1000, 4);
    CHECK(st.ok && st.bytes == L * lb && opened.load() == 4 && tids.size() == 4);
    std::vector<uint64_t> want(L);
    const auto bounds = uniform_bounds(L, 4);
    for (uint64_t l = 0; l < L; ++l) {
        want[l] = fnv1a64(src.data() + l * lb, lb);
        CHECK(st.layer_checksums[l] == want[l]);
        CHECK(st.claimed_by[l] == chunk_of(l, L, 4) && bounds[st.claimed_by[l]] <= l);
    }
    CHECK(std::memcmp(ar.data(), src.data(), src.size()) == 0);
    CHECK(st.first_bad_layer(want) == -1);
    std::vector<uint64_t> bad = want; bad[4] ^= 1; CHECK(st.first_bad_layer(bad) == 4);   // a bad read names its layer
    CHECK(st.gib_per_second() >= 0.0);
    LoadStats zero; zero.bytes = 1 << 20; zero.ns = 0; CHECK(zero.gib_per_second() == 0.0);   // no time elapsed -> 0
    // Miss bytes: only the misses cross the bus.
    CHECK(miss_bytes(1.0) == 0.0 && std::fabs(miss_bytes(0.0) - 663.6e6) < 1 && std::fabs(miss_bytes(0.75) - 165.9e6) < 1);
    // Stream: chunk-sized transfers of the same total into one reused chunk-byte destination.
    const uint64_t chunk = 1ull << 20;
    void* d = nullptr; CHECK(cudaMalloc(&d, chunk) == cudaSuccess);
    StreamStats ss = stream_bandwidth(ar, d, chunk, 2);
    CHECK(ss.ok && ss.passes == 2 && ss.bytes == 2 * (bytes / chunk * chunk) && ss.transfers == 2 * (bytes / chunk) && ss.gbps > 0);
    std::vector<uint8_t> back(chunk);
    CHECK(cudaMemcpy(back.data(), d, chunk, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(back.data(), ar.data() + (bytes / chunk - 1) * chunk, chunk) == 0);   // last transfer wins in the reused buffer
    std::printf("stream: %.2f GB/s, %.2f GiB/s\n", ss.gbps, ss.gib_per_second());
    cudaFree(d);
    ar.release(); CHECK(!ar.reserved());
    if (fails) { std::printf("PINNED ARENA TESTS FAILED (%d)\n", fails); return 1; }
    std::printf("PINNED ARENA TESTS PASSED\n");
    return 0;
}
