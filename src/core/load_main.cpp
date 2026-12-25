// load_main.cpp - the expert load driver (PinnedExpertArena theory): reserves the page-locked arena (reporting a fallback
// from 2 MiB pages), loads the expert file with one pread handle per thread, prints the per-layer FNV-1a checksums and
// the load rate, measures the host->device expert stream, and prints what the VRAM hit rate is worth per token.
//   load_main                                   self-test on a synthetic expert file (exit 0 when every check holds)
//   load_main <file> <layers> <blobs/layer> <blob bytes> [threads] [chunk]
#if defined(__has_include) && __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#endif
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "baloon/core_pinned_hw.hpp"

using namespace baloon::hw;

namespace {

// One handle per loader thread: the factory opens the file again for every thread that asks.
ReaderFactory file_readers(const std::string& path, std::vector<int>& fds) {
    return [&path, &fds]() -> Reader {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return Reader();
        fds.push_back(fd);   // closed by the caller after the load (pushes happen before any read)
        return [fd](uint64_t off, uint64_t n, uint8_t* dst) {
            for (uint64_t done = 0; done < n;) {
                const ssize_t r = ::pread(fd, dst + done, (size_t)(n - done), (off_t)(off + done));
                if (r <= 0) return false;
                done += (uint64_t)r;
            }
            return true;
        };
    };
}

int run(const std::string& path, uint64_t layers, uint64_t bpl, uint64_t blob, unsigned threads, uint64_t chunk,
        const std::vector<uint64_t>* expected) {
    const uint64_t total = layers * bpl * blob;
    PinnedArena arena;
    if (!arena.reserve(total, 64ull << 20)) { std::fprintf(stderr, "cannot reserve %llu bytes\n", (unsigned long long)total); return 1; }
    std::printf("arena: %llu bytes, %s, registered %llu (slice %llu), locked tail %llu%s\n", (unsigned long long)total,
                page_backing_name(arena.backing()), (unsigned long long)arena.registered_bytes(), (unsigned long long)arena.slice_bytes(),
                (unsigned long long)arena.locked_bytes(), arena.locked_ok() ? "" : " (mlock failed)");
    if (!arena.fallback_reason().empty()) std::printf("arena fallback: %s\n", arena.fallback_reason().c_str());

    std::vector<int> fds; fds.reserve(threads);
    const LoadStats st = load_experts(arena, file_readers(path, fds), layers, bpl, blob, chunk, threads);
    for (int fd : fds) ::close(fd);
    std::printf("load: %s, %llu bytes in %llu reads by %zu handles, %.2f GiB/s\n", st.ok ? "ok" : "FAILED",
                (unsigned long long)st.bytes, (unsigned long long)st.reads, fds.size(), st.gib_per_second());
    if (!st.ok) return 1;
    for (uint64_t L = 0; L < layers; ++L)
        std::printf("layer %3llu  fnv1a64 %016llx  thread %u\n", (unsigned long long)L, (unsigned long long)st.layer_checksums[L], st.claimed_by[L]);
    if (expected) {
        const int64_t bad = st.first_bad_layer(*expected);
        if (bad >= 0) { std::printf("checksum mismatch at layer %lld\n", (long long)bad); return 1; }
        std::printf("checksums: all %llu layers match\n", (unsigned long long)layers);
    }

    const uint64_t sc = chunk < total ? chunk : total;
    void* dev = nullptr;
    if (cudaMalloc(&dev, (size_t)sc) != cudaSuccess) { clear_error(); std::printf("stream: no device buffer\n"); return 1; }
    const StreamStats ss = stream_bandwidth(arena, dev, sc, 3);
    cudaFree(dev);
    std::printf("stream: %s, %llu transfers of %llu bytes, %.2f GB/s (%.2f GiB/s)\n", ss.ok ? "ok" : "FAILED",
                (unsigned long long)ss.transfers, (unsigned long long)sc, ss.gbps, ss.gib_per_second());
    if (!ss.ok) return 1;
    for (double h : {0.0, 0.5, 0.8, 0.95}) {
        const double mb = miss_bytes(h);
        std::printf("hit rate %.2f: %.1f MB/token over the bus, %.1f tok/s bus-bound\n", h, mb / 1e6, ss.gbps > 0 && mb > 0 ? ss.gbps * 1e9 / mb : 0.0);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 5) {
        const unsigned threads = argc > 5 ? (unsigned)std::strtoul(argv[5], nullptr, 10) : 8;
        const uint64_t chunk = argc > 6 ? std::strtoull(argv[6], nullptr, 10) : (8ull << 20);
        return run(argv[1], std::strtoull(argv[2], nullptr, 10), std::strtoull(argv[3], nullptr, 10), std::strtoull(argv[4], nullptr, 10),
                   threads, chunk, nullptr);
    }
    if (argc != 1) { std::fprintf(stderr, "usage: %s [<file> <layers> <blobs/layer> <blob bytes> [threads] [chunk]]\n", argv[0]); return 2; }
    // Self-test: 5 layers x 4 blobs x 96 KiB, 3 threads, checked against checksums computed here.
    const uint64_t layers = 5, bpl = 4, blob = 96 * 1024, lb = bpl * blob;
    char tmpl[] = "/tmp/load_main_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) { std::perror("mkstemp"); return 1; }
    std::vector<uint8_t> buf(layers * lb);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)((i * 2654435761u) >> 11);
    const bool wrote = ::write(fd, buf.data(), buf.size()) == (ssize_t)buf.size();
    ::close(fd);
    std::vector<uint64_t> want(layers);
    for (uint64_t L = 0; L < layers; ++L) want[L] = fnv1a64(buf.data() + L * lb, lb);
    const int rc = wrote ? run(tmpl, layers, bpl, blob, 3, 100000, &want) : 1;
    ::unlink(tmpl);
    std::printf(rc == 0 ? "LOAD MAIN SELF-TEST PASSED\n" : "LOAD MAIN SELF-TEST FAILED\n");
    return rc;
}
