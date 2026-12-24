// expert_parity.cpp - the CPU expert path on a real blob of the pack: the VNNI kernel against the scalar oracle fed the
// SAME int8 activations (asserted <= 3e-3: only evaluation order differs), against an oracle fed exact f32 activations
// (the activation contract's cost, reported only), the contract asserted observable (> 1e-4), and structural checks
// that the blob decodes to live scales and that the next expert is different data.
// usage: expert_parity <experts.bin> <layer> <expert>     exit 0 passed/skipped, 1 failed, 2 bad arguments or I/O
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include "baloon/kern_cpu_expert.hpp"
#include "synth_blob.hpp"

using namespace baloon::kern;
namespace g = baloon::kern::q2geo;

static uint64_t blob_index(uint64_t layer, uint64_t e) { return layer * 512 + e; }
// Independent transcription of the fp16 rule: +-0, Inf/NaN, normal (exponent +112, mantissa << 13), subnormal.
static float f16_at(const uint8_t* p) {
    const uint32_t h = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0 && m == 0) bits = s << 31;
    else if (e == 31) bits = (s << 31) | 0x7F800000u | (m << 13);
    else if (e == 0) {   // subnormal: normalize (k <= 10 shifts, exponent 113 - k stays normal in f32)
        uint32_t k = 0, mm = m;
        while (!(mm & 0x400)) { mm <<= 1; ++k; }
        bits = (s << 31) | ((113 - k) << 23) | ((mm & 1023) << 13);
    } else bits = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
static int code_at(const uint8_t* row, uint32_t j) { return (row[j >> 2] >> (2 * (j & 3))) & 3; }
// f32 row: sum_j (c_j - 1) * d_{j/64} * x_j, with exact float activations.
static double row_f32(const uint8_t* codes, const uint8_t* scales, uint32_t n, const float* x) {
    double acc = 0;
    for (uint32_t j = 0; j < n; ++j) acc += (double)(code_at(codes, j) - 1) * f16_at(scales + 2 * (j / g::QK)) * x[j];
    return acc;
}
static void expert_f32(const uint8_t* b, const float* x, float* out) {
    std::vector<float> act(g::FF);
    for (uint32_t r = 0; r < g::FF; ++r) {
        const double gt = row_f32(b + g::O_GU_CODES + (size_t)(2 * r) * g::ROW_GU, b + g::O_GU_SCALES + (size_t)(2 * r) * g::SC_GU * 2, g::H, x);
        const double up = row_f32(b + g::O_GU_CODES + (size_t)(2 * r + 1) * g::ROW_GU, b + g::O_GU_SCALES + (size_t)(2 * r + 1) * g::SC_GU * 2, g::H, x);
        act[r] = (float)(gt / (1.0 + std::exp(-gt)) * up);
    }
    for (uint32_t r = 0; r < g::H; ++r)
        out[r] = (float)row_f32(b + g::O_D_CODES + (size_t)r * g::ROW_D, b + g::O_D_SCALES + (size_t)r * g::SC_D * 2, g::FF, act.data());
}
static double rel_l1(const float* a, const float* b, uint32_t n, double* mean_ref) {
    double num = 0, den = 0;
    for (uint32_t i = 0; i < n; ++i) { num += std::fabs((double)a[i] - b[i]); den += std::fabs((double)b[i]); }
    if (mean_ref) *mean_ref = den / n;
    return num / std::max(den, 1e-30);
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: expert_parity <experts.bin> <layer> <expert>\n"); return 2; }
    const long long layer = std::atoll(argv[2]), e = std::atoll(argv[3]);
    if (layer < 0 || e < 0 || e >= 512) { std::fprintf(stderr, "bad layer/expert\n"); return 2; }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> blob(g::BLOB), next(g::BLOB);
    f.seekg((std::streamoff)(blob_index(layer, e) * g::BLOB));
    if (!f.read((char*)blob.data(), g::BLOB) || !f.read((char*)next.data(), g::BLOB)) { std::fprintf(stderr, "cannot read blob %llu and the next\n", (unsigned long long)blob_index(layer, e)); return 2; }
    if (!cpu_features().usable()) { std::printf("SKIPPED (not passed): %s\n", cpu_features().reason()); return 0; }
    int failed = 0;
    // structural: live gate/up scales, next blob differs
    uint64_t nz = 0, tot = 0; bool finite = true;
    for (uint64_t i = g::O_GU_SCALES; i < g::O_D_SCALES; i += 2, ++tot) { const float s = f16_at(&blob[i]); nz += s != 0.f; finite &= std::isfinite(s); }
    const bool live = nz > tot / 2 && finite;
    uint64_t diff = 0;
    for (uint64_t i = 0; i < g::BLOB; ++i) diff += blob[i] != next[i];
    const bool differs = g::BLOB < diff * 10;
    std::printf("structural: %llu/%llu gate/up scales non-zero, %s; next blob differs in %.1f%% of bytes\n",
                (unsigned long long)nz, (unsigned long long)tot, finite ? "all finite" : "NON-FINITE", 100.0 * diff / g::BLOB);
    if (!live || !differs) { std::printf("FAIL structural\n"); ++failed; }
    u2120530232::Rng r(23);
    std::vector<float> x(g::H), vnni(g::H), scal(g::H), f32(g::H);
    for (float& v : x) v = r.unit();
    auto s = std::make_unique<ExpertScratch>();
    s2_expert_vnni(blob.data(), x.data(), vnni.data(), *s);
    s2_expert_scalar(blob.data(), x.data(), scal.data());
    expert_f32(blob.data(), x.data(), f32.data());
    double mean = 0;
    const double k = rel_l1(vnni.data(), scal.data(), g::H, &mean);
    const double c = rel_l1(scal.data(), f32.data(), g::H, nullptr);
    std::printf("kernel vs scalar oracle (same int8): rel_l1 %.3g (mean |ref| %.3g) %s\n", k, mean, k <= 3e-3 ? "ok" : "FAIL > 3e-3");
    std::printf("contract cost, int8 oracle vs f32 oracle: rel_l1 %.3g (reported only)\n", c);
    if (k > 3e-3) ++failed;
    if (!(c > 1e-4)) { std::printf("FAIL: contract not observable (<= 1e-4), check 1 would be vacuous\n"); ++failed; }
    std::printf("expert_parity: %s\n", failed ? "FAILED" : "PASSED");
    return failed ? 1 : 0;
}
