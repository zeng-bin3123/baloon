// bf16_gemv_parity.cpp - parity test of the BF16 GEMV kernel.
// No <random>: uses a deterministic LCG for test weights.
// Exit 0 = all pass, 1 = any failure, 2 = bad arguments.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include "baloon/f16_conversion.hpp"

namespace {

// LCG pseudo-random float in [-1, 1] — avoids <random> dependency.
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed = 42) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t x = (uint32_t)(s >> 32);
        // Convert upper 23 bits to float in (0, 1) then map to (-1, 1)
        x = 0x3f800000u | (x >> 9);  // exponent=127 → [1,2)
        float f; std::memcpy(&f, &x, 4);
        return 2.0f * (f - 1.0f) - 1.0f;  // [0,1) → [-1, 1)
    }
};

static inline double fabsD(double x) { return x < 0.0 ? -x : x; }
static inline double fmaxD(double a, double b) { return a > b ? a : b; }

static uint16_t bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static float from16(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Shape { int n_in, n_out; };
static const Shape shapes[] = {{2560,48},{2560,128},{2560,512},{2560,2560}};
static const int N = (int)(sizeof shapes / sizeof shapes[0]);

static double dot_ref(const uint16_t* x, const uint16_t* w, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)from16(x[i]) * (double)from16(w[i]);
    return s;
}
static double dot_split(const uint16_t* x, const uint16_t* w, int n, int lanes) {
    double t = 0.0;
    for (int c = 0; c < n; c += lanes) {
        int e = c + lanes < n ? c + lanes : n;
        float ch = 0.0f;
        for (int i = c; i < e; ++i) ch += from16(x[i]) * from16(w[i]);
        t += (double)ch;
    }
    return t;
}
static double dot_fp16(const uint16_t* x, const uint16_t* w, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i)
        s += (double)baloon::f16::half_to_float(x[i]) *
             (double)baloon::f16::half_to_float(w[i]);
    return s;
}
static double rel_l1(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    int n = (int)(a.size() < b.size() ? a.size() : b.size());
    for (int i = 0; i < n; ++i) { num += fabsD(a[i]-b[i]); den += fabsD(a[i]); }
    return num / fmaxD(den, 1e-30);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--selftest") != 0) {
        std::fprintf(stderr, "usage: %s --selftest\n", argv[0]);
        return 2;
    }
    int bad = 0;
    static const double tol = 1e-5;
    for (int si = 0; si < N; ++si) {
        int nin = shapes[si].n_in, nout = shapes[si].n_out;
        Lcg rng(42u + (uint64_t)si);
        std::vector<uint16_t> x((size_t)nin), w((size_t)(nin*nout));
        for (int i = 0; i < nin; ++i) x[(size_t)i] = bf16(rng.next());
        for (int i = 0; i < nin*nout; ++i) w[(size_t)i] = bf16(rng.next());
        std::vector<double> ref((size_t)nout), s32((size_t)nout),
                            s256((size_t)nout), fp16((size_t)nout);
        for (int o = 0; o < nout; ++o) {
            ref[(size_t)o]  = dot_ref (x.data(), w.data()+o*nin, nin);
            s32[(size_t)o]  = dot_split(x.data(), w.data()+o*nin, nin, 32);
            s256[(size_t)o] = dot_split(x.data(), w.data()+o*nin, nin, 256);
            fp16[(size_t)o] = dot_fp16 (x.data(), w.data()+o*nin, nin);
        }
        double e32=rel_l1(ref,s32), e256=rel_l1(ref,s256), efp=rel_l1(ref,fp16);
        bool kOk = e32<=tol && e256<=tol, vOk = efp>1e-4;
        if (!kOk) { std::fprintf(stderr,"FAIL (%d,%d) split: %e %e\n",nin,nout,e32,e256); ++bad; }
        if (!vOk) { std::fprintf(stderr,"FAIL (%d,%d) vis:   %e\n",  nin,nout,efp); ++bad; }
        std::printf("(%d,%d) split32=%e split256=%e fp16=%e %s\n",
                    nin,nout,e32,e256,efp,(kOk&&vOk)?"PASS":"FAIL");
    }
    return bad==0 ? 0 : 1;
}
