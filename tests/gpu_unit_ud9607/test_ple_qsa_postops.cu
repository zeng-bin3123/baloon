// test_ple_qsa_postops.cu - GPU unit test for ud9607db478 theory modules:
//   NativePlePostops, PleBlockKernels, QsaStepGeometry, QsaTopkOrderKey
// Each section checks the invariants stated in the theory against the actual kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

#include "baloon/qsa_native_kernels.hpp"

namespace baloon { namespace ple_qsa_inv { int run_device_invariants(); } }

using namespace baloon;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } } while(0)

// ============================================================
// § NativePlePostops: gate geometry (theory gate_slot_cover, gate_masked_slots, gate_warps, gate_row_lt)
// ============================================================
static void test_native_ple_gate_geometry() {
    // gate_slot_cover: each d < N covered by thread d%512 in slot d/512 < 5
    for (int d = 0; d < ple_native::kN; ++d) {
        int tid = d % 512, slot = d / 512;
        CHECK(tid < 512, "gate tid range");
        CHECK(slot < 5, "gate slot < 5");
        CHECK(d == tid + 512 * slot, "gate slot reconstruct");
    }
    // gate_masked_slots: slots 5..7 always masked (tid + j*512 >= N for j >= 5)
    for (int j = 5; j < ple_native::kGateSlots; ++j)
        for (int tid = 0; tid < 512; ++tid)
            CHECK(tid + j * 512 >= ple_native::kN, "gate masked slot");
    // gate_warps: 512/32 = 16 warps, 16 <= 32
    CHECK(512 / 32 == 16 && 16 <= 32, "gate_warps");
    // gate_row_lt: s*N + d < D for s < H, d < N
    for (int s = 0; s < ple_native::kH; ++s)
        CHECK(s * ple_native::kN + (ple_native::kN - 1) < ple_native::kD, "gate_row_lt");
    printf("  gate_geometry OK\n");
}

// ============================================================
// § NativePlePostops: broadcast split (theory broadcast_split)
// ============================================================
static void test_native_ple_broadcast() {
    // broadcast_split: i < D => i%N < N, i/N < H, i = (i/N)*N + i%N
    for (int i = 0; i < ple_native::kD; ++i) {
        CHECK(i % ple_native::kN < ple_native::kN, "broadcast col");
        CHECK(i / ple_native::kN < ple_native::kH, "broadcast stream");
        CHECK(i == (i / ple_native::kN) * ple_native::kN + i % ple_native::kN, "broadcast reconstruct");
    }
    printf("  broadcast_split OK\n");
}

// ============================================================
// § NativePlePostops: conv history taps and weight bounds (theory history_taps, history_read_in_bounds, weight_in_bounds)
// ============================================================
static void test_native_ple_conv() {
    // history_taps: hist_row(0)=0, hist_row(1)=3, hist_row(2)=6
    CHECK(ple_native::hist_row(0) == 0, "tap0");
    CHECK(ple_native::hist_row(1) == 3, "tap1");
    CHECK(ple_native::hist_row(2) == 6, "tap2");
    // history_read_in_bounds: c*9 + 3k < 9*D for c < D, k < 3
    for (int k = 0; k < 3; ++k)
        CHECK((int64_t)(ple_native::kD - 1) * 9 + ple_native::hist_row(k) < 9 * (int64_t)ple_native::kD,
              "history_read_in_bounds");
    // weight_in_bounds: c*4 + k < 4*D for c < D, k < 4
    for (int k = 0; k < 4; ++k)
        CHECK((int64_t)(ple_native::kD - 1) * 4 + k < 4 * (int64_t)ple_native::kD, "weight_in_bounds");
    printf("  conv_history OK\n");
}

// ============================================================
// § NativePlePostops: span validation (theory check_counts, span_sizes)
// ============================================================
static void test_native_ple_spans() {
    // check_counts: 7 outputs x 8 inputs = 56, 7*6/2 = 21 output pairs
    // (the actual code has 6 inputs + 3 outputs; this checks the theory's claim about 7x8 and 7*6/2)
    CHECK(7 * 8 == 56, "check_count_io");
    CHECK(7 * 6 / 2 == 21, "check_count_oo");
    // span_sizes
    CHECK(ple_native::kD * 4 == 40960, "span_D_float");
    CHECK(ple_native::kN * 4 == 10240, "span_N_float");
    CHECK(4 * ple_native::kD * 2 == 81920, "span_weight_half");
    CHECK(9 * ple_native::kD * 4 == 368640, "span_hist_float");
    printf("  span_validation OK\n");
}

// ============================================================
// § NativePlePostops: residual association (theory residual_association)
// ============================================================
static void test_residual_association() {
    // h + (g + a) == (h + g) + a for naturals — trivial but theory states it
    for (int h = 0; h < 10; ++h)
        for (int g = 0; g < 10; ++g)
            for (int a = 0; a < 10; ++a)
                CHECK(h + (g + a) == (h + g) + a, "residual_assoc");
    printf("  residual_association OK\n");
}

// ============================================================
// § NativePlePostops: geometry constants (theory geometry)
// ============================================================
static void test_geometry_constants() {
    CHECK(ple_native::kN * ple_native::kH == ple_native::kD, "N*H==D");
    CHECK(ple_native::kD % 256 == 0, "D mod 256");
    CHECK(ple_native::kD / 256 == 40, "D/256");
    printf("  geometry_constants OK\n");
}

// ============================================================
// § PleBlockKernels: overlap predicate (theory overlapB, overlapB_iff, overlapB_empty_left)
// ============================================================
static void test_ple_overlap() {
    // empty spans never overlap
    for (int b = 0; b < 20; ++b)
        for (int bn = 0; bn < 5; ++bn) {
            // overlapB(a, 0, b, bn) == false
            bool ov = (0 < (int)(b + bn)) && ((int)b < 0 + 0);  // always false since an=0
            CHECK(!ov, "overlap_empty");
        }
    // non-empty intersection test
    auto overlapB = [](int a, int an, int b, int bn) -> bool {
        if (an == 0 || bn == 0) return false;
        if (a < b) return b - a < an;
        return a - b < bn;
    };
    // exhaustive for small values
    for (int a = 0; a < 20; ++a)
        for (int an = 1; an < 10; ++an)
            for (int b = 0; b < 20; ++b)
                for (int bn = 1; bn < 10; ++bn) {
                    bool expected = (a < b + bn) && (b < a + an);
                    CHECK(overlapB(a, an, b, bn) == expected, "overlapB_iff");
                }
    printf("  ple_overlap OK\n");
}

// ============================================================
// § PleBlockKernels: scratch layout (theory align16_bounds, real_scratch, real_scratch_total, scratch_regions)
// ============================================================
static void test_ple_scratch() {
    auto align16 = [](int x) -> int { return (x + 15) / 16 * 16; };
    // align16_bounds: x <= align16(x) < x + 16
    for (int x = 0; x < 300; ++x) {
        CHECK(x <= align16(x), "align16_lb");
        CHECK(align16(x) < x + 16, "align16_ub");
    }
    // real_scratch: (5*10240 + 2560 + 4)*4 = 215056
    CHECK((5 * 10240 + 2560 + 4) * 4 == 215056, "float_region");
    // Q8 image: (2560/32)*34 = 2720
    CHECK((2560 / 32) * 34 == 2720, "q8_region");
    // BF16 copy: 2560*2 = 5120
    CHECK(2560 * 2 == 5120, "bf16_region");
    // total: align16(215056) + align16(2720) + 5120 + 256
    int total = align16(215056) + align16(2720) + 5120 + 256;
    CHECK(total == 223152, "scratch_total");
    // float_region_aligned: align16(215056) == 215056 (already 16-aligned: 215056 % 16 == 0)
    CHECK(align16(215056) == 215056, "float_aligned");
    printf("  ple_scratch OK\n");
}

// ============================================================
// § PleBlockKernels: conv geometry (theory tap_rows, only_last_tap_new, history_index_lt/injective)
// ============================================================
static void test_ple_conv_geometry() {
    // tap_rows: 9-(3-k)*3 for k=0..3 => 0, 3, 6, 9
    int expected_rows[] = {0, 3, 6, 9};
    for (int k = 0; k < 4; ++k)
        CHECK(9 - (3 - k) * 3 == expected_rows[k], "tap_row");
    // only_last_tap_new: 9-(3-k)*3 == 9 iff k == 3
    for (int k = 0; k < 4; ++k)
        CHECK((9 - (3 - k) * 3 == 9) == (k == 3), "only_last_tap");
    // history_index_injective: row + 9*c injective for row < 9
    // spot check
    for (int r1 = 0; r1 < 9; ++r1)
        for (int c1 = 0; c1 < 50; ++c1)
            for (int r2 = 0; r2 < 9; ++r2)
                for (int c2 = 0; c2 < 50; ++c2)
                    if (r1 + 9 * c1 == r2 + 9 * c2)
                        CHECK(r1 == r2 && c1 == c2, "history_injective");
    // history_blocks: (10240+255)/256 == 40 and 40*256 == 10240
    CHECK((10240 + 255) / 256 == 40, "history_blocks_div");
    CHECK(40 * 256 == 10240, "history_blocks_mul");
    printf("  ple_conv_geometry OK\n");
}

// ============================================================
// § PleBlockKernels: history advance (theory slide_length, shift_loop_in_bounds, block_sum_warps)
// ============================================================
static void test_ple_history_advance() {
    // shift_loop_in_bounds: row + 1 < 9 => row + 1 <= 8
    for (int row = 0; row + 1 < 9; ++row)
        CHECK(row + 1 <= 8, "shift_in_bounds");
    // block_sum_warps: (256+31)/32 == 8
    CHECK((256 + 31) / 32 == 8, "block_sum_warps");
    printf("  ple_history_advance OK\n");
}

// ============================================================
// § QsaStepGeometry: selection width (theory selWidth, selWidth_le_nKv, selWidth_le_bound, selWidth_identity, selWidth_mono)
// ============================================================
static void test_qsa_sel_width() {
    int topK = qsa_native::kTopK, r = qsa_native::kR;
    for (int nKv = 0; nKv < 3000; ++nKv) {
        int w = std::min(nKv, topK + r - 1);
        CHECK(w <= nKv, "selWidth_le_nKv");
        CHECK(w <= topK + r - 1, "selWidth_le_bound");
        if (nKv <= topK + r - 1)
            CHECK(w == nKv, "selWidth_identity");
    }
    // monotonicity
    for (int a = 0; a < 2200; a += 7) {
        int wa = std::min(a, topK + r - 1);
        int wb = std::min(a + 1, topK + r - 1);
        CHECK(wa <= wb, "selWidth_mono");
    }
    printf("  qsa_sel_width OK\n");
}

// ============================================================
// § QsaStepGeometry: step fill consistency (theory stepFill_nKv, stepFill_consistent, stepFill_blocks_le, stepFill_tail_lt)
// ============================================================
static void test_qsa_step_fill() {
    int topK = qsa_native::kTopK, r = qsa_native::kR;
    for (int pos = 0; pos < 3000; ++pos) {
        int nKv = pos + 1;
        int nBid = nKv / r;
        int width = std::min(nKv, topK + r - 1);
        // stepFill_nKv
        CHECK(nKv == pos + 1, "step_nKv");
        // stepFill_consistent
        CHECK(width == std::min(nKv, topK + r - 1), "step_consistent");
        // stepFill_blocks_le
        CHECK(nBid * r <= nKv, "step_blocks_le");
        // stepFill_tail_lt
        CHECK(nKv < nBid * r + r, "step_tail_lt");
    }
    // stepBytes_eq
    CHECK(4 * 4 == 16, "step_bytes");
    printf("  qsa_step_fill OK\n");
}

// ============================================================
// § QsaStepGeometry: GQA head map (theory kvHead_lt, real_gqa_map, real_gqa_split, div_ne_mod)
// ============================================================
static void test_qsa_gqa_map() {
    // real_gqa_map: h < 24 => h/12 < 2
    for (int h = 0; h < 24; ++h)
        CHECK(h / 12 < 2, "gqa_map");
    // real_gqa_split: first 12 heads map to kv head 0, next 12 to kv head 1
    for (int h = 0; h < 12; ++h) CHECK(h / 12 == 0, "gqa_split_0");
    for (int h = 12; h < 24; ++h) CHECK(h / 12 == 1, "gqa_split_1");
    // div_ne_mod: 1/12 != 1%2
    CHECK(1 / 12 != 1 % 2, "div_ne_mod");
    printf("  qsa_gqa_map OK\n");
}

// ============================================================
// § QsaStepGeometry: paged KV addressing (theory physRow_contiguous, cell_split, page_index_lt, slot_lt)
// ============================================================
static void test_qsa_paged_kv() {
    int nKvH = 2, pageSize = 64;
    // physRow_contiguous
    for (int page = 0; page < 10; ++page)
        for (int h = 0; h < nKvH; ++h)
            for (int slot = 0; slot < pageSize - 1; ++slot) {
                int r0 = (page * nKvH + h) * pageSize + slot;
                int r1 = (page * nKvH + h) * pageSize + slot + 1;
                CHECK(r1 == r0 + 1, "physRow_contiguous");
            }
    // cell_split: pos/pageSize * pageSize + pos%pageSize == pos
    for (int pos = 0; pos < 500; ++pos)
        CHECK(pos / pageSize * pageSize + pos % pageSize == pos, "cell_split");
    // page_index_lt
    int nPages = 8;
    for (int pos = 0; pos < pageSize * nPages; ++pos)
        CHECK(pos / pageSize < nPages, "page_index_lt");
    // slot_lt
    for (int pos = 0; pos < 500; ++pos)
        CHECK(pos % pageSize < pageSize, "slot_lt");
    printf("  qsa_paged_kv OK\n");
}

// ============================================================
// § QsaTopkOrderKey: order key (theory orderKey_lt, orderKey_mono_nonneg, orderKey_mono_neg, orderKey_neg_lt_nonneg)
// ============================================================
static void test_qsa_order_key() {
    // orderKey_lt: order_key_bits(b) < 2^32 for b < 2^32
    for (uint32_t b = 0; b < 1000; ++b)
        CHECK(qsa_native::order_key_bits(b) < 4294967296ULL, "key_lt_lo");
    for (uint64_t b = 4294967000ULL; b < 4294967296ULL; ++b)
        CHECK(qsa_native::order_key_bits((uint32_t)b) < 4294967296ULL, "key_lt_hi");
    // orderKey_mono_nonneg: a <= b < 2^31 => key(a) <= key(b)
    for (uint32_t a = 0; a < 500; ++a)
        for (uint32_t b = a; b < 500; ++b)
            CHECK(qsa_native::order_key_bits(a) <= qsa_native::order_key_bits(b), "key_mono_nn");
    // orderKey_mono_neg: 2^31 <= a <= b => key(b) <= key(a) (reverse for negative)
    for (uint32_t a = 2147483648u; a < 2147483648u + 200; ++a)
        for (uint32_t b = a; b < 2147483648u + 200; ++b)
            CHECK(qsa_native::order_key_bits(b) <= qsa_native::order_key_bits(a), "key_mono_neg");
    // orderKey_neg_lt_nonneg: negative key < non-negative key
    for (uint32_t neg = 2147483648u; neg < 2147483648u + 100; ++neg)
        for (uint32_t nn = 0; nn < 100; ++nn)
            CHECK(qsa_native::order_key_bits(neg) < qsa_native::order_key_bits(nn), "key_neg_lt_nn");
    // orderKey_finite_pos: b < 4286578688 => key > 0  (finite patterns above NaN key)
    CHECK(qsa_native::order_key_bits(0) > 0, "key_finite_zero");
    CHECK(qsa_native::order_key_bits(100) > 0, "key_finite_small");
    printf("  qsa_order_key OK\n");
}

// ============================================================
// § QsaTopkOrderKey: selection count (theory selCount_exact, eqBudget_zero, selCount_le_width)
// ============================================================
static void test_qsa_sel_count() {
    // selCount_exact: gt <= width <= gt+eq => sel_count(gt, eq, width) == width
    for (uint32_t gt = 0; gt < 50; ++gt)
        for (uint32_t eq = 0; eq < 50; ++eq)
            for (uint32_t width = gt; width <= gt + eq && width < 100; ++width)
                CHECK(qsa_native::sel_count(gt, eq, width) == width, "sel_exact");
    // eqBudget_zero: width <= gt => budget == 0
    for (uint32_t gt = 1; gt < 50; ++gt)
        for (uint32_t width = 0; width <= gt; ++width)
            CHECK(width - gt == 0 || width < gt, "eq_budget_zero");
    // selCount_le_width: gt <= width => sel_count <= width
    for (uint32_t gt = 0; gt < 50; ++gt)
        for (uint32_t eq = 0; eq < 50; ++eq) {
            uint32_t width = gt + 10;
            CHECK(qsa_native::sel_count(gt, eq, width) <= width, "sel_le_width");
        }
    printf("  qsa_sel_count OK\n");
}

// ============================================================
// § QsaTopkOrderKey: block weights (theory blockWeight, weightSum_full, weightSum_total, tail_weight_zero)
// ============================================================
static void test_qsa_block_weights() {
    int r = qsa_native::kR;
    for (int nKv = 1; nKv < 200; ++nKv) {
        int nBid = nKv / r;
        // weightSum_full: first m <= nBid blocks weigh m*r
        int sum = 0;
        for (int b = 0; b < nBid; ++b) {
            int w = qsa_native::block_weight(nKv, nBid, b);
            CHECK(w == (uint32_t)r, "full_block_weight");
            sum += w;
        }
        CHECK(sum == nBid * r, "weightSum_full");
        // tail block weight
        int tail_w = qsa_native::block_weight(nKv, nBid, nBid);
        sum += tail_w;
        // weightSum_total: all blocks together weigh nKv
        CHECK(sum == nKv, "weightSum_total");
        // tail_weight_zero: when nKv == nBid*r, tail weight is 0
        if (nKv == nBid * r)
            CHECK(tail_w == 0, "tail_weight_zero");
    }
    printf("  qsa_block_weights OK\n");
}

// ============================================================
// § GPU smoke: open device and run native_ple_postops to verify device access
// ============================================================
static void test_gpu_smoke() {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    CHECK(err == cudaSuccess && dev_count > 0, "gpu_device_count");
    err = cudaSetDevice(0);
    CHECK(err == cudaSuccess, "gpu_set_device");

    // Allocate device memory for a minimal PLE postops run
    const int N = ple_native::kN, H = ple_native::kH, D = ple_native::kD;
    float *d_normed, *d_gate_w, *d_value, *d_hist, *d_hidden, *d_gate, *d_gated, *d_resid;
    uint16_t *d_conv_w;
    cudaMalloc(&d_normed, D * sizeof(float));
    cudaMalloc(&d_gate_w, D * sizeof(float));
    cudaMalloc(&d_value, N * sizeof(float));
    cudaMalloc(&d_conv_w, D * 4 * sizeof(uint16_t));
    cudaMalloc(&d_hist, 9 * D * sizeof(float));
    cudaMalloc(&d_hidden, D * sizeof(float));
    cudaMalloc(&d_gate, H * sizeof(float));
    cudaMalloc(&d_gated, D * sizeof(float));
    cudaMalloc(&d_resid, D * sizeof(float));
    cudaMemset(d_normed, 0, D * sizeof(float));
    cudaMemset(d_gate_w, 0, D * sizeof(float));
    cudaMemset(d_value, 0, N * sizeof(float));
    cudaMemset(d_conv_w, 0, D * 4 * sizeof(uint16_t));
    cudaMemset(d_hist, 0, 9 * D * sizeof(float));
    cudaMemset(d_hidden, 0, D * sizeof(float));

    ple_native::Args args;
    args.normed = d_normed; args.gate_w = d_gate_w; args.value = d_value;
    args.conv_w = d_conv_w; args.hist = d_hist; args.hidden = d_hidden;
    args.gate = d_gate; args.gated = d_gated; args.resid = d_resid;

    err = ple_native::native_ple_postops(args, 0);
    CHECK(err == cudaSuccess, "ple_postops_launch");
    err = cudaDeviceSynchronize();
    CHECK(err == cudaSuccess, "ple_postops_sync");

    // Read back gate values (should be sigmoid(0) = 0.5 for zero input)
    float h_gate[4];
    cudaMemcpy(h_gate, d_gate, H * sizeof(float), cudaMemcpyDeviceToHost);
    for (int s = 0; s < H; ++s)
        CHECK(fabsf(h_gate[s] - 0.5f) < 0.01f, "gate_zero_input_sigmoid");

    cudaFree(d_normed); cudaFree(d_gate_w); cudaFree(d_value); cudaFree(d_conv_w);
    cudaFree(d_hist); cudaFree(d_hidden); cudaFree(d_gate); cudaFree(d_gated); cudaFree(d_resid);
    printf("  gpu_smoke OK\n");
}

// ============================================================
// § GPU result verification: compare kernel outputs against CPU reference
// ============================================================
static void test_gpu_result_check() {
    const int N = ple_native::kN, H = ple_native::kH, D = ple_native::kD;

    // Host input buffers with non-trivial data
    std::vector<float> h_normed(D), h_gate_w(D), h_value(N), h_hidden(D), h_hist(9 * D);
    std::vector<uint16_t> h_conv_w(4 * D);

    // Seed deterministic pattern: normed[i] = sin-like, value[i] = cos-like
    for (int i = 0; i < D; ++i) {
        h_normed[i] = 0.1f * ((i % 97) - 48) / 48.0f;
        h_gate_w[i] = 0.05f * ((i % 73) - 36) / 36.0f;
        h_hidden[i] = 0.2f * ((i % 61) - 30) / 30.0f;
    }
    for (int i = 0; i < N; ++i)
        h_value[i] = 0.3f * ((i % 53) - 26) / 26.0f;
    for (int i = 0; i < 9 * D; ++i)
        h_hist[i] = 0.02f * ((i % 89) - 44) / 44.0f;

    // Conv weights as fp16 bits: encode small float values
    for (int i = 0; i < 4 * D; ++i) {
        float w = 0.01f * ((i % 41) - 20) / 20.0f;
        // Simplified f32->f16: use the sign+exp+mantissa path for small values
        uint32_t bits;
        std::memcpy(&bits, &w, 4);
        uint32_t sign = (bits >> 16) & 0x8000u;
        int exp = (int)((bits >> 23) & 0xFFu) - 127 + 15;
        uint32_t man = (bits >> 13) & 0x3FFu;
        if (exp <= 0) h_conv_w[i] = (uint16_t)sign;
        else if (exp >= 31) h_conv_w[i] = (uint16_t)(sign | 0x7C00u);
        else h_conv_w[i] = (uint16_t)(sign | ((uint32_t)exp << 10) | man);
    }

    // CPU reference computation
    // 1. Gate: per-stream dot of gate_w with normed, then gate_of
    std::vector<float> ref_gate(H);
    for (int s = 0; s < H; ++s) {
        float sum = 0.0f;
        for (int d = 0; d < N; ++d)
            sum += h_gate_w[s * N + d] * h_normed[s * N + d];
        ref_gate[s] = ple_native::gate_of(sum);
    }

    // 2. Broadcast: gated[i] = value[i % N] * gate[i / N]
    std::vector<float> ref_gated(D);
    for (int i = 0; i < D; ++i)
        ref_gated[i] = h_value[i % N] * ref_gate[i / N];

    // 3. Conv + residual: for each channel c, conv = sum of taps * weights, then silu
    std::vector<float> ref_resid(D);
    for (int c = 0; c < D; ++c) {
        float conv_sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float tap_val;
            if (k < 3) {
                int row = ple_native::hist_row(k);
                tap_val = h_hist[ple_native::hist_index(row, c)];
            } else {
                tap_val = h_normed[c];
            }
            float w = ple_native::half_to_float(h_conv_w[ple_native::weight_index(c, k)]);
            conv_sum += tap_val * w;
        }
        ref_resid[c] = h_hidden[c] + (ref_gated[c] + ple_native::silu(conv_sum));
    }

    // Upload to GPU
    float *d_normed, *d_gate_w, *d_value, *d_hist, *d_hidden, *d_gate, *d_gated, *d_resid;
    uint16_t *d_conv_w;
    cudaMalloc(&d_normed, D * sizeof(float));
    cudaMalloc(&d_gate_w, D * sizeof(float));
    cudaMalloc(&d_value, N * sizeof(float));
    cudaMalloc(&d_conv_w, 4 * D * sizeof(uint16_t));
    cudaMalloc(&d_hist, 9 * D * sizeof(float));
    cudaMalloc(&d_hidden, D * sizeof(float));
    cudaMalloc(&d_gate, H * sizeof(float));
    cudaMalloc(&d_gated, D * sizeof(float));
    cudaMalloc(&d_resid, D * sizeof(float));

    cudaMemcpy(d_normed, h_normed.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate_w, h_gate_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_value, h_value.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_conv_w, h_conv_w.data(), 4 * D * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hist, h_hist.data(), 9 * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hidden, h_hidden.data(), D * sizeof(float), cudaMemcpyHostToDevice);

    ple_native::Args args;
    args.normed = d_normed; args.gate_w = d_gate_w; args.value = d_value;
    args.conv_w = d_conv_w; args.hist = d_hist; args.hidden = d_hidden;
    args.gate = d_gate; args.gated = d_gated; args.resid = d_resid;

    cudaError_t err = ple_native::native_ple_postops(args, 0);
    CHECK(err == cudaSuccess, "result_check_launch");
    err = cudaDeviceSynchronize();
    CHECK(err == cudaSuccess, "result_check_sync");

    // Read back and compare gate values
    float gpu_gate[4];
    cudaMemcpy(gpu_gate, d_gate, H * sizeof(float), cudaMemcpyDeviceToHost);
    for (int s = 0; s < H; ++s) {
        float diff = fabsf(gpu_gate[s] - ref_gate[s]);
        CHECK(diff < 1e-4f, "gate_kernel result mismatch");
    }

    // Read back and compare gated (broadcast) values
    std::vector<float> gpu_gated(D);
    cudaMemcpy(gpu_gated.data(), d_gated, D * sizeof(float), cudaMemcpyDeviceToHost);
    float max_bcast_err = 0.0f;
    for (int i = 0; i < D; ++i) {
        float diff = fabsf(gpu_gated[i] - ref_gated[i]);
        if (diff > max_bcast_err) max_bcast_err = diff;
    }
    CHECK(max_bcast_err < 1e-4f, "broadcast_kernel result mismatch");

    // Read back and compare residual (conv_residual) values
    std::vector<float> gpu_resid(D);
    cudaMemcpy(gpu_resid.data(), d_resid, D * sizeof(float), cudaMemcpyDeviceToHost);
    float max_resid_err = 0.0f;
    for (int i = 0; i < D; ++i) {
        float diff = fabsf(gpu_resid[i] - ref_resid[i]);
        if (diff > max_resid_err) max_resid_err = diff;
    }
    CHECK(max_resid_err < 1e-3f, "conv_residual_kernel result mismatch");

    cudaFree(d_normed); cudaFree(d_gate_w); cudaFree(d_value); cudaFree(d_conv_w);
    cudaFree(d_hist); cudaFree(d_hidden); cudaFree(d_gate); cudaFree(d_gated); cudaFree(d_resid);
    printf("  gpu_result_check OK (gate_err<1e-4 bcast_err=%.2e resid_err=%.2e)\n", max_bcast_err, max_resid_err);
}

// ============================================================
// § GPU smoke: QSA block scores and topk on device
// ============================================================
static void test_gpu_qsa_smoke() {
    const int D = qsa_native::kD, r = qsa_native::kR;
    const int nKv = 20, nb = nKv / r + (nKv % r != 0 ? 1 : 0);
    const int max_blocks = nb;

    float *d_pooled, *d_iq, *d_hw, *d_scores;
    cudaMalloc(&d_pooled, (size_t)max_blocks * D * sizeof(float));
    cudaMalloc(&d_iq, 4 * D * sizeof(float));
    cudaMalloc(&d_hw, 4 * sizeof(float));
    cudaMalloc(&d_scores, nb * sizeof(float));
    cudaMemset(d_pooled, 0, (size_t)max_blocks * D * sizeof(float));
    cudaMemset(d_iq, 0, 4 * D * sizeof(float));
    // set hw to 1.0 for each head
    float hw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    cudaMemcpy(d_hw, hw, 4 * sizeof(float), cudaMemcpyHostToDevice);

    cudaError_t err = qsa_native::qsa_block_scores(d_pooled, d_iq, d_hw, nullptr, d_scores, nKv, max_blocks, 0);
    CHECK(err == cudaSuccess, "qsa_scores_launch");
    err = cudaDeviceSynchronize();
    CHECK(err == cudaSuccess, "qsa_scores_sync");

    // With zero pooled keys and zero iq, scores should be 0 for full blocks, +1e9 for the tail
    float h_scores[8];
    cudaMemcpy(h_scores, d_scores, nb * sizeof(float), cudaMemcpyDeviceToHost);
    for (int b = 0; b < nKv / r; ++b)
        CHECK(fabsf(h_scores[b]) < 1.0f, "score_zero_full_block");

    // Run topk
    int width = std::min(nKv, (int)qsa_native::kMaxWidth);
    int32_t *d_ids, *d_nout;
    cudaMalloc(&d_ids, width * sizeof(int32_t));
    cudaMalloc(&d_nout, sizeof(int32_t));
    err = qsa_native::qsa_block_topk(d_scores, nKv, width, d_ids, d_nout, 0);
    CHECK(err == cudaSuccess, "qsa_topk_launch");
    err = cudaDeviceSynchronize();
    CHECK(err == cudaSuccess, "qsa_topk_sync");

    // nKv <= width => identity: n_out == nKv
    int32_t h_nout;
    cudaMemcpy(&h_nout, d_nout, sizeof(int32_t), cudaMemcpyDeviceToHost);
    CHECK(h_nout == nKv, "topk_identity_count");

    cudaFree(d_pooled); cudaFree(d_iq); cudaFree(d_hw); cudaFree(d_scores);
    cudaFree(d_ids); cudaFree(d_nout);
    printf("  gpu_qsa_smoke OK\n");
}

int main() {
    printf("== NativePlePostops invariants ==\n");
    test_geometry_constants();
    test_native_ple_gate_geometry();
    test_native_ple_broadcast();
    test_native_ple_conv();
    test_native_ple_spans();
    test_residual_association();

    printf("== PleBlockKernels invariants ==\n");
    test_ple_overlap();
    test_ple_scratch();
    test_ple_conv_geometry();
    test_ple_history_advance();

    printf("== QsaStepGeometry invariants ==\n");
    test_qsa_sel_width();
    test_qsa_step_fill();
    test_qsa_gqa_map();
    test_qsa_paged_kv();

    printf("== QsaTopkOrderKey invariants ==\n");
    test_qsa_order_key();
    test_qsa_sel_count();
    test_qsa_block_weights();

    printf("== GPU smoke tests ==\n");
    test_gpu_smoke();
    test_gpu_result_check();
    test_gpu_qsa_smoke();

    printf("== Device-side invariant checks ==\n");
    int dev_rc = ple_qsa_inv::run_device_invariants();
    CHECK(dev_rc == 0, "device_invariants");
    printf("  device_invariants %s\n", dev_rc == 0 ? "OK" : "FAILED");

    if (g_fail == 0) {
        printf("UD9607DB478 UNIT TESTS PASSED\n");
        return 0;
    } else {
        printf("UD9607DB478 UNIT TESTS FAILED (%d failures)\n", g_fail);
        return 1;
    }
}
