// synth_blob.hpp - deterministic synthetic S2 expert blobs for the unit u2120530232 CPU tests: random code bytes and
// fp16 scales 0x1C00 + r % 0x800 (positive normal fp16 in [2^-8, 2^-6)), so no row is trivially zero.
#pragma once
#include <cstdint>
#include <vector>

#include "baloon/kern_geometry.hpp"

namespace u2120530232 {
// xorshift64*: the same stream on every machine.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
    float unit() { return (float)((next() >> 40) & 0xFFFFFF) / 16777216.f * 2.f - 1.f; }
};
inline uint16_t synth_scale(uint64_t r) { return (uint16_t)(0x1C00 + r % 0x0800); }
inline void make_blob(uint64_t seed, uint8_t* b) {
    namespace g = baloon::kern::q2geo;
    Rng r(seed);
    for (uint64_t i = 0; i < g::O_GU_SCALES; ++i) b[i] = (uint8_t)r.next();   // gate/up and down code planes
    for (uint64_t i = g::O_GU_SCALES; i + 1 < g::BLOB; i += 2) {                 // both fp16 scale planes
        const uint16_t h = synth_scale(r.next());
        b[i] = (uint8_t)(h & 0xFF); b[i + 1] = (uint8_t)(h >> 8);
    }
}
inline std::vector<uint8_t> make_blob(uint64_t seed) {
    std::vector<uint8_t> b(baloon::kern::q2geo::BLOB);
    make_blob(seed, b.data());
    return b;
}
}  // namespace u2120530232
