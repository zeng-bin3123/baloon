// expert_multi_test.cpp - every token of s2_expert_vnni_multi for n = 1..MAXT must be bitwise equal to the single-token
// kernel on synthetic blobs (4 experts); `--bench [E]` times one thread over E experts (default 256, ~354 MB, beyond
// L3) for n = 1..5 and reports the extra cost of each additional token routed to an expert.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "baloon/kern_cpu_expert.hpp"
#include "synth_blob.hpp"

using namespace baloon::kern;
using u2120530232::Rng;

// Experts used: 4 for the bitwise test, argv[2] or 256 for the bench.
static uint32_t expert_count(bool bench, int argc, char** argv) {
    if (!bench) return 4;
    return argc > 2 ? (uint32_t)std::max(1, std::atoi(argv[2])) : 256u;
}
// (us/base - 1)/(n - 1): recovers c when us = base * (1 + c * (n - 1)); 0 for n = 1.
static double extra_cost(double us, double base, uint32_t n) { return n <= 1 ? 0.0 : (us / base - 1.0) / (double)(n - 1); }

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    if (!cpu_features().usable()) { std::printf("SKIPPED: %s\n", cpu_features().reason()); return 0; }
    const uint32_t E = expert_count(bench, argc, argv);
    std::vector<uint8_t> blobs((size_t)E * q2geo::BLOB);
    for (uint32_t e = 0; e < E; ++e) u2120530232::make_blob(1000 + e, blobs.data() + (size_t)e * q2geo::BLOB);
    Rng r(7);
    std::vector<float> x((size_t)MAXT * H);
    for (float& v : x) v = r.unit();
    auto ss = std::make_unique<ExpertScratch>();
    auto sm = std::make_unique<ExpertScratchMulti>();
    if (!bench) {
        uint32_t fail = 0, compared = 0;
        std::vector<float> one(H), multi((size_t)MAXT * H);
        for (uint32_t e = 0; e < E; ++e) {
            const uint8_t* b = blobs.data() + (size_t)e * q2geo::BLOB;
            for (uint32_t n = 1; n <= MAXT; ++n) {
                s2_expert_vnni_multi(b, x.data(), n, multi.data(), *sm);
                for (uint32_t t = 0; t < n; ++t) {
                    s2_expert_vnni(b, x.data() + (size_t)t * H, one.data(), *ss);
                    ++compared;
                    if (std::memcmp(one.data(), multi.data() + (size_t)t * H, H * sizeof(float)) != 0) {
                        ++fail;
                        std::printf("FAIL expert %u n=%u token %u: multi differs from single\n", e, n, t);
                    }
                }
            }
        }
        std::printf("expert_multi_test: %u comparisons (%u per expert), %u failures\n", compared, compared / E, fail);
        if (compared != E * 36) { std::printf("FAIL: expected 36 comparisons per expert\n"); return 1; }
        return fail == 0 ? 0 : 1;
    }
    std::vector<float> out((size_t)MAXT * H);
    double base = 0;
    for (uint32_t n = 1; n <= 5; ++n) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t e = 0; e < E; ++e) s2_expert_vnni_multi(blobs.data() + (size_t)e * q2geo::BLOB, x.data(), n, out.data(), *sm);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / E;
        if (n == 1) base = us;
        std::printf("n=%u  %.1f us/expert  x%.3f  extra-token cost %.3f\n", n, us, us / base, extra_cost(us, base, n));
    }
    return 0;
}
