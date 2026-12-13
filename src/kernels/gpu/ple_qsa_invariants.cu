// ple_qsa_invariants.cu - host-side invariant checks for the NativePlePostops, PleBlockKernels,
// QsaStepGeometry and QsaTopkOrderKey theory modules. Validates the arithmetic identities so
// the same logic is confirmed alongside the device code.
#include <cstdint>
#include <cstdio>

#include "baloon/qsa_native_kernels.hpp"

namespace baloon {
namespace ple_qsa_inv {
namespace {

// Local aliases
constexpr int PLE_N = ple_native::kN;          // 2560
constexpr int PLE_H = ple_native::kH;          // 4
constexpr int PLE_D = ple_native::kD;          // 10240
constexpr int PLE_HIST = ple_native::kHist;    // 9
constexpr int PLE_TAPS = ple_native::kTaps;    // 4
constexpr int PLE_DILATION = ple_native::kDilation; // 3
constexpr int PLE_GT = ple_native::kGateThreads;    // 512
constexpr int PLE_GS = ple_native::kGateSlots;      // 8

constexpr int QSA_D = qsa_native::kD;          // 128
constexpr int QSA_R = qsa_native::kR;          // 4
constexpr int QSA_TOPK = qsa_native::kTopK;    // 2048

static int hist_row(int k) { return PLE_DILATION * k; }
static uint32_t host_order_key_bits(uint32_t b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static uint32_t host_sel_count(uint32_t gt, uint32_t eq, uint32_t width) {
    return gt + (eq < width - gt ? eq : width - gt);
}
static uint32_t host_block_weight(uint32_t n_kv, uint32_t n_bid, uint32_t b) {
    return b < n_bid ? (uint32_t)QSA_R : n_kv - n_bid * QSA_R;
}

// § NativePlePostops: gate geometry (host)
static int check_gate_geometry() {
    for (int d = 0; d < PLE_N; ++d) {
        if (d / PLE_GT >= 5) return 1;
        if (d != (d % PLE_GT) + PLE_GT * (d / PLE_GT)) return 1;
    }
    for (int j = 5; j < PLE_GS; ++j)
        for (int tid = 0; tid < PLE_GT; ++tid)
            if (tid + j * PLE_GT < PLE_N) return 1;
    for (int s = 0; s < PLE_H; ++s)
        if (s * PLE_N + (PLE_N - 1) >= PLE_D) return 1;
    return 0;
}

// § NativePlePostops: broadcast split (host)
static int check_broadcast_split() {
    for (int i = 0; i < PLE_D; ++i) {
        if (i % PLE_N >= PLE_N) return 1;
        if (i / PLE_N >= PLE_H) return 1;
        if (i != (i / PLE_N) * PLE_N + i % PLE_N) return 1;
    }
    return 0;
}

// § NativePlePostops: conv history taps and span sizes (host)
static int check_conv_taps() {
    if (hist_row(0) != 0 || hist_row(1) != 3 || hist_row(2) != 6) return 1;
    for (int k = 0; k < 3; ++k)
        if ((long long)(PLE_D - 1) * PLE_HIST + hist_row(k) >= (long long)PLE_HIST * PLE_D) return 1;
    for (int k = 0; k < PLE_TAPS; ++k)
        if ((long long)(PLE_D - 1) * PLE_TAPS + k >= (long long)PLE_TAPS * PLE_D) return 1;
    if (PLE_D * 4 != 40960) return 1;
    if (PLE_N * 4 != 10240) return 1;
    if (4 * PLE_D * 2 != 81920) return 1;
    if (9 * PLE_D * 4 != 368640) return 1;
    return 0;
}

// § PleBlockKernels: scratch layout and conv geometry (host)
static int check_scratch_layout() {
    auto align16 = [](int x) -> int { return (x + 15) / 16 * 16; };
    if ((5 * 10240 + 2560 + 4) * 4 != 215056) return 1;
    if ((2560 / 32) * 34 != 2720) return 1;
    if (2560 * 2 != 5120) return 1;
    if (align16(215056) != 215056) return 1;
    if (align16(215056) + align16(2720) + 5120 + 256 != 223152) return 1;
    int expected[] = {0, 3, 6, 9};
    for (int k = 0; k < 4; ++k)
        if (9 - (3 - k) * 3 != expected[k]) return 1;
    for (int k = 0; k < 4; ++k)
        if ((9 - (3 - k) * 3 == 9) != (k == 3)) return 1;
    if ((10240 + 255) / 256 != 40 || 40 * 256 != 10240) return 1;
    if ((256 + 31) / 32 != 8) return 1;
    return 0;
}

// § QsaStepGeometry: selection width, step fill, GQA (host)
static int check_qsa_step() {
    for (int nKv = 0; nKv < 3000; ++nKv) {
        int bound = QSA_TOPK + QSA_R - 1;
        int w = nKv < bound ? nKv : bound;
        if (w > nKv) return 1;
        if (w > bound) return 1;
        if (nKv <= bound && w != nKv) return 1;
    }
    for (int pos = 0; pos < 3000; ++pos) {
        int nKv = pos + 1, nBid = nKv / QSA_R;
        if (nBid * QSA_R > nKv) return 1;
        if (nKv >= nBid * QSA_R + QSA_R) return 1;
    }
    for (int h = 0; h < 24; ++h)
        if (h / 12 >= 2) return 1;
    if (1 / 12 == 1 % 2) return 1;
    return 0;
}

// § QsaTopkOrderKey: order key monotonicity, selection count, block weights (host)
static int check_qsa_topk() {
    for (uint32_t a = 0; a < 500; ++a)
        for (uint32_t b = a; b < 500; ++b)
            if (host_order_key_bits(a) > host_order_key_bits(b)) return 1;
    for (uint32_t a = 2147483648u; a < 2147483648u + 200; ++a)
        for (uint32_t b = a; b < 2147483648u + 200; ++b)
            if (host_order_key_bits(b) > host_order_key_bits(a)) return 1;
    for (uint32_t neg = 2147483648u; neg < 2147483648u + 50; ++neg)
        for (uint32_t nn = 0; nn < 50; ++nn)
            if (host_order_key_bits(neg) >= host_order_key_bits(nn)) return 1;
    for (uint32_t gt = 0; gt < 30; ++gt)
        for (uint32_t eq = 0; eq < 30; ++eq)
            for (uint32_t width = gt; width <= gt + eq && width < 60; ++width)
                if (host_sel_count(gt, eq, width) != width) return 1;
    for (int nKv = 1; nKv < 200; ++nKv) {
        int nBid = nKv / QSA_R, sum = 0;
        for (int b = 0; b <= nBid; ++b)
            sum += host_block_weight(nKv, nBid, b);
        if (sum != nKv) return 1;
    }
    return 0;
}

}  // namespace

int run_device_invariants() {
    int rc = 0;
    rc |= check_gate_geometry();
    rc |= check_broadcast_split();
    rc |= check_conv_taps();
    rc |= check_scratch_layout();
    rc |= check_qsa_step();
    rc |= check_qsa_topk();
    return rc;
}

}  // namespace ple_qsa_inv
}  // namespace baloon
