// Minimal test harness for unit u8f88: CHECK records a failure; the run exits non-zero if any occurred.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace testh {
inline long& failures() { static long f = 0; return f; }
inline long& checks() { static long c = 0; return c; }
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint32_t u32() { return (uint32_t)(next() >> 16); }
    uint32_t below(uint32_t n) { return n ? u32() % n : 0; }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
};
}  // namespace testh

#define CHECK(cond) \
    do { \
        ++testh::checks(); \
        if (!(cond)) { \
            if (++testh::failures() <= 50) \
                std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

#define CHECK_MSG(cond, ...) \
    do { \
        ++testh::checks(); \
        if (!(cond)) { \
            if (++testh::failures() <= 50) { \
                std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
                std::fprintf(stderr, __VA_ARGS__); \
                std::fprintf(stderr, "\n"); \
            } \
        } \
    } while (0)

#define RUN(fn) run_test(#fn, fn)

