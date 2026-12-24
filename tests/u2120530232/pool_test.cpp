// pool_test.cpp - the expert pool on ten real experts of one layer: output bit-identical to a serial run, every job run
// exactly once (sentinel-filled outputs), 200 consecutive batches correct, batch sizes around the worker count, and the
// per-layer time as the best of 20 with the spread that exposes a contended machine.
// usage: pool_test <experts.bin> [layer]   (expert e of the layer is blob layer*512 + e)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include "baloon/kern_cpu_pool.hpp"
#include "synth_blob.hpp"

using namespace baloon::kern;

static uint64_t expert_index(uint64_t layer, uint64_t e) { return layer * 512 + e; }
static const uint32_t kSentinelBits = 0x7FC0DEADu;   // a NaN payload no kernel result produces
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint32_t untouched(const std::vector<float>& o) {
    uint32_t n = 0;
    for (float v : o) n += bits(v) == kSentinelBits;
    return n;
}
static std::vector<uint32_t> batch_sizes(uint32_t w) {
    std::vector<uint32_t> out;
    for (uint32_t n : {1u, 2u, w > 1 ? w - 1 : 1u, w, w + 1, 10u})
        if (n >= 1 && n <= 10) out.push_back(n);
    return out;
}
static bool contended(double median, double best) { return 3 * best < 2 * median; }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: pool_test <experts.bin> [layer]\n"); return 2; }
    const uint64_t layer = argc > 2 ? (uint64_t)std::atoll(argv[2]) : 0;
    if (!cpu_features().usable()) { std::printf("SKIPPED: %s (not passed)\n", cpu_features().reason()); return 0; }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> blobs(10 * q2geo::BLOB);
    for (uint32_t e = 0; e < 10; ++e) {
        f.seekg((std::streamoff)(expert_index(layer, e) * q2geo::BLOB));
        if (!f.read((char*)blobs.data() + (size_t)e * q2geo::BLOB, q2geo::BLOB)) { std::fprintf(stderr, "cannot read expert %u\n", e); return 2; }
    }
    u2120530232::Rng r(11);
    std::vector<float> x(H);
    for (float& v : x) v = r.unit();
    // serial reference
    std::vector<std::vector<float>> ref(10, std::vector<float>(H));
    auto s = std::make_unique<ExpertScratch>();
    for (uint32_t e = 0; e < 10; ++e) s2_expert_vnni(blobs.data() + (size_t)e * q2geo::BLOB, x.data(), ref[e].data(), *s);
    ExpertPool pool(0, true, true);
    const uint32_t w = pool.threads();
    std::printf("pool: %u workers\n", w);
    std::vector<ExpertScratch> scr(10);
    std::vector<std::vector<float>> out(10, std::vector<float>(H));
    std::vector<ExpertJob> jobs(10);
    for (uint32_t e = 0; e < 10; ++e) jobs[e] = {blobs.data() + (size_t)e * q2geo::BLOB, x.data(), out[e].data(), &scr[e]};
    uint32_t bad = 0;
    auto check = [&](uint32_t n, const char* what) {
        for (uint32_t e = 0; e < n; ++e) {
            const uint32_t u = untouched(out[e]);
            if (u) { ++bad; std::printf("FAIL %s: expert %u has %u untouched outputs (dropped job)\n", what, e, u); continue; }
            if (std::memcmp(out[e].data(), ref[e].data(), H * 4) != 0) { ++bad; std::printf("FAIL %s: expert %u differs from serial\n", what, e); }
        }
    };
    auto reset = [&] { for (auto& o : out) for (float& v : o) std::memcpy(&v, &kSentinelBits, 4); };
    reset(); pool.run(jobs.data(), 10); check(10, "run");
    reset(); if (!pool.run_split(jobs.data(), 10)) pool.run(jobs.data(), 10); check(10, "run_split");
    for (int i = 0; i < 200; ++i) { reset(); if (!pool.run_split(jobs.data(), 10)) pool.run(jobs.data(), 10); check(10, "repeat"); if (bad) break; }
    for (uint32_t n : batch_sizes(w)) { reset(); if (!pool.run_split(jobs.data(), n)) pool.run(jobs.data(), n); check(n, "batch size"); }
    std::vector<double> ms;
    for (int i = 0; i < 20; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!pool.run_split(jobs.data(), 10)) pool.run(jobs.data(), 10);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const double best = ms.front(), median = ms[10], worst = ms.back();
    const double gbs = 10.0 * q2geo::BLOB / (best * 1e-3) / 1e9;
    std::printf("layer: best %.3f ms  median %.3f  worst %.3f  %.2f GB/s  48 layers %.1f ms (%.1f tok/s)  per-core vs 6: %.2f GB/s%s\n",
                best, median, worst, gbs, best * 48, 1000.0 / (best * 48), gbs * 6 / w,
                contended(median, best) ? "  [CONTENDED: median/best > 1.5]" : "");
    std::printf("pool_test: %s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
