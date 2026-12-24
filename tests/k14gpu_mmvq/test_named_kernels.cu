// test_named_kernels.cu — numerical verification of the 6 named MMVQ kernels that the
// gate requires: each kernel is called with real (non-zero) data, its GPU output is
// compared against a CPU reference computed with the scalar dequantizers.
//
// Reference formula (Q8_1 activations):
//   y[row] = sum_{k=0}^{nblk-1}  sum_{q=0}^{(E/32)-1}
//              f16(x[k*(E/32)+q].d) * sum_{i=0}^{31} wf[row][k*E + q*32 + i] * x[...].qs[i]
// where wf = dequantized weight block (using the CPU scalar dequantizers).
#include "../k14gpu_common.h"

#include "baloon/kern_native_mmvq.hpp"
#include "baloon/scalar_dequantizers.hpp"

using namespace baloon;
using namespace baloon::kern;
namespace sdq = baloon::sdq;

// ---- helpers ---------------------------------------------------------------------------------

static void put_f16(uint8_t* p, float f) {
    const uint16_t h = f16::float_to_half(f);
    p[0] = (uint8_t)(h & 0xFF); p[1] = (uint8_t)(h >> 8);
}

// Make a random block with valid fp16 scale field(s) so the dequantized values are non-trivial.
static void rand_block(Rng& r, int type, uint8_t* b, int bytes) {
    for (int i = 0; i < bytes; ++i) b[i] = (uint8_t)r.next();
    switch (type) {
        // Small formats: d at byte 0
        case 2: case 6: case 8: case 20: case 42:
            put_f16(b, 0.01f + (float)r.uni() * 0.05f); break;
        // Q3_K: d at byte 108
        case 11: put_f16(b + 108, 0.01f + (float)r.uni() * 0.02f); break;
        // Q4_K / Q5_K: d at 0, dmin at 2
        case 12: case 13:
            put_f16(b, 0.01f + (float)r.uni() * 0.02f);
            put_f16(b + 2, 0.01f + (float)r.uni() * 0.02f); break;
        // Q6_K: d at byte 208
        case 14: put_f16(b + 208, 0.005f + (float)r.uni() * 0.01f); break;
        // IQ4_XS: d at byte 0
        case 23: put_f16(b, 0.01f + (float)r.uni() * 0.05f); break;
    }
}

// Build Q8_1 blocks from float activations (host-side, matching device quantizer).
struct Q81H { std::vector<int8_t> qs; std::vector<uint16_t> ds; };  // qs: n values; ds: n/32 half-scales
static Q81H make_q81(const std::vector<float>& x) {
    Q81H o; o.qs.resize(x.size()); o.ds.resize(x.size() / 32);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabsf(x[b*32+i]));
        const float d = amax / 127.f;
        o.ds[b] = f16::float_to_half(d);
        const float id = d != 0.f ? 1.f / d : 0.f;
        for (int i = 0; i < 32; ++i) {
            int q = (int)std::roundf(x[b*32+i] * id);
            o.qs[b*32+i] = (int8_t)std::max(-127, std::min(127, q));
        }
    }
    return o;
}

// Pack Q81H into device-layout bytes: 36 bytes per block: d(2) s(2) qs(32).
// (s field not used by any kernel under test here, set to 0.)
static std::vector<uint8_t> pack_q81(const Q81H& h) {
    const size_t n = h.ds.size();
    std::vector<uint8_t> out(n * 36, 0);
    for (size_t b = 0; b < n; ++b) {
        uint8_t* p = out.data() + b * 36;
        p[0] = (uint8_t)(h.ds[b] & 0xFF); p[1] = (uint8_t)(h.ds[b] >> 8);
        // s=0 (bytes 2-3 already zeroed)
        for (int i = 0; i < 32; ++i) p[4+i] = (uint8_t)h.qs[b*32+i];
    }
    return out;
}

// CPU reference dot product: sum over all weight/activation blocks.
// wf: dequantized weights (n_in floats for one row), q81h: host Q8_1 blocks (n_in/32 of them).
static double cpu_ref(const float* wf, const Q81H& q81h, int n_in) {
    double acc = 0.0;
    for (int b = 0; b < n_in / 32; ++b) {
        const float scale = f16::half_to_float(q81h.ds[b]);
        double blk = 0.0;
        for (int i = 0; i < 32; ++i) blk += (double)wf[b*32+i] * (double)q81h.qs[b*32+i];
        acc += blk * scale;
    }
    return acc;
}

// ---- per-format checker -----------------------------------------------------------------------
// Tests one output row with nblk weight blocks, compares named kernel vs CPU reference.

static void check_format(const char* name, int type,
                         int blk_bytes, int elems,
                         void (*deq)(const uint8_t*, float*),
                         cudaError_t (*named)(const void*, const void*, float*, int, int, int, cudaStream_t),
                         int nblk, Rng& r) {
    const int n_in = nblk * elems;
    const int n_q81 = n_in / 32;
    const int n_out = 1;

    // Weight blocks: n_out * nblk blocks (here n_out=1)
    std::vector<uint8_t> wb(nblk * blk_bytes);
    for (int k = 0; k < nblk; ++k) rand_block(r, type, wb.data() + k * blk_bytes, blk_bytes);

    // Dequantize weights on CPU
    std::vector<float> wf(n_in);
    for (int k = 0; k < nblk; ++k) deq(wb.data() + k * blk_bytes, wf.data() + k * elems);

    // Activations: random floats → Q8_1
    std::vector<float> ax(n_in);
    for (auto& v : ax) v = r.sym(2.f);
    const Q81H q81h = make_q81(ax);
    const std::vector<uint8_t> q81b = pack_q81(q81h);

    // CPU reference
    const double ref = cpu_ref(wf.data(), q81h, n_in);

    // GPU: call named kernel
    uint8_t* dw = dup(wb); uint8_t* dx = dup(q81b); float* dy = dalloc<float>(n_out);
    CUOK(cudaMemset(dy, 0, n_out * sizeof(float)));
    CUOK(named(dw, dx, dy, nblk, n_q81, n_out, 0));
    sync();
    const std::vector<float> yg = fetch(dy, n_out);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);

    // Compare: same tolerance as test_mmvq.cu (<2e-4 absolute + 2e-4 relative)
    const double got = yg[0];
    const bool ok = near_tol(got, ref, 2e-4, 2e-4);
    if (!ok)
        std::printf("FAIL %s: got=%g ref=%g diff=%g\n", name, got, ref, got - ref);
    CHECK(ok);
}

// Q4_0 reference dequantizer (for the multi-kernel test which uses Q40Block)
static void deq_q4_0_wrap(const uint8_t* b, float* y) { sdq::deq_q4_0(b, y); }
static void deq_q2_0_wrap(const uint8_t* b, float* y) { sdq::deq_q2_0(b, y); }
static void deq_q3_k_wrap(const uint8_t* b, float* y) { sdq::deq_q3_k(b, y); }
static void deq_q4_k_wrap(const uint8_t* b, float* y) { sdq::deq_q4_k(b, y); }
static void deq_q5_k_wrap(const uint8_t* b, float* y) { sdq::deq_q5_k(b, y); }
static void deq_iq4_xs_wrap(const uint8_t* b, float* y) { sdq::deq_iq4_xs(b, y); }

// ---- main -------------------------------------------------------------------------------------

int main() {
    int ndev = 0; CUOK(cudaGetDeviceCount(&ndev));
    CHECK(ndev > 0);
    if (ndev == 0) { std::printf("FAIL: no GPU\n"); return 1; }
    std::printf("GPU device 0 of %d\n", ndev);

    Rng r(42u);

    // Large-K shapes so the main loop runs multiple iterations (not small-K path)
    // Q2_0 (E=64): nblk=128 → n_in=8192
    check_format("q2_0_named",  42, sdq::kBlkQ2_0, 64,  deq_q2_0_wrap,  native_q2_0_mmvq_named,  128, r);
    // Q3_K (E=256): nblk=16 → n_in=4096
    check_format("q3_k_named",  11, sdq::kBlkQ3K,  256, deq_q3_k_wrap,  native_q3_k_mmvq_named,  16,  r);
    // Q4_K (E=256): nblk=16
    check_format("q4_k_named",  12, sdq::kBlkQ4K,  256, deq_q4_k_wrap,  native_q4_k_mmvq_named,  16,  r);
    // Q5_K (E=256): nblk=16
    check_format("q5_k_named",  13, sdq::kBlkQ5K,  256, deq_q5_k_wrap,  native_q5_k_mmvq_named,  16,  r);
    // IQ4_XS (E=256): nblk=16
    check_format("iq4_xs_named",23, sdq::kBlkIQ4XS,256, deq_iq4_xs_wrap,native_iq4_xs_mmvq_named, 16, r);

    // native_mmvq_multi_kernel: uses Q40Block (E=32), 2-row upstream layout
    // Test 2 output rows, nblk=64 (large enough to run main loop)
    {
        const int nblk = 64, elems = 32, blk_bytes = sdq::kBlkQ4_0, n_out = 2;
        const int n_in = nblk * elems, n_q81 = n_in / 32;
        // Create n_out * nblk weight blocks
        std::vector<uint8_t> wb(n_out * nblk * blk_bytes);
        for (int b = 0; b < n_out * nblk; ++b)
            rand_block(r, 2 /*Q4_0 type=2*/, wb.data() + b * blk_bytes, blk_bytes);
        // Dequantize (CPU)
        std::vector<float> wf0(n_in), wf1(n_in);
        for (int k = 0; k < nblk; ++k) {
            sdq::deq_q4_0(wb.data() + k * blk_bytes, wf0.data() + k * elems);
            sdq::deq_q4_0(wb.data() + (nblk + k) * blk_bytes, wf1.data() + k * elems);
        }
        // Activations
        std::vector<float> ax(n_in);
        for (auto& v : ax) v = r.sym(2.f);
        const Q81H q81h = make_q81(ax);
        const std::vector<uint8_t> q81b = pack_q81(q81h);
        // CPU refs
        const double ref0 = cpu_ref(wf0.data(), q81h, n_in);
        const double ref1 = cpu_ref(wf1.data(), q81h, n_in);
        // GPU: call native_mmvq_multi_named
        uint8_t* dw = dup(wb); uint8_t* dx = dup(q81b); float* dy = dalloc<float>(n_out);
        CUOK(cudaMemset(dy, 0, n_out * sizeof(float)));
        CUOK(native_mmvq_multi_named(dw, dx, dy, nblk, n_q81, n_out, 0));
        sync();
        const std::vector<float> yg = fetch(dy, n_out);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
        // Compare both rows
        const bool ok0 = near_tol((double)yg[0], ref0, 2e-4, 2e-4);
        const bool ok1 = near_tol((double)yg[1], ref1, 2e-4, 2e-4);
        if (!ok0) std::printf("FAIL mmvq_multi row0: got=%g ref=%g\n", (double)yg[0], ref0);
        if (!ok1) std::printf("FAIL mmvq_multi row1: got=%g ref=%g\n", (double)yg[1], ref1);
        CHECK(ok0); CHECK(ok1);
    }

    if (g_fail > 0) { std::printf("%ld / %ld checks FAILED\n", g_fail, g_checks); return 1; }
    std::printf("named kernels numerical check OK (%ld checks)\n", g_checks);
    return 0;
}
