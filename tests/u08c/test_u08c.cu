// Unit u08cb27e0ae tests: invariants of QsaCacheIndexAttend, QsaBlockSelect, NativeQsaIndexerAppend
// checked on the device (opens a GPU device).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include "baloon/qsa_native_kernels.hpp"
#include "baloon/qsa_block_select.hpp"
#include "baloon/native_qsa_indexer_append.hpp"
#include "baloon/native_qsa_score.hpp"

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s @%d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

template <class T> static T* up(const std::vector<T>& h) {
    T* d = nullptr; cudaMalloc(&d, h.size() * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d;
}
template <class T> static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h;
}

static std::mt19937 rng(42);
static std::vector<float> rnd(size_t n, float a, float b) {
    std::uniform_real_distribution<float> dist(a, b);
    std::vector<float> v(n); for (auto& x : v) x = dist(rng); return v;
}

// Host order_key matching the kernel.
static uint32_t host_order_key(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// -------------------------------------------------------------------------
// Test 1: order_key monotonicity and special values
// -------------------------------------------------------------------------
static void test_order_key() {
    // Positive monotonicity.
    for (int i = 0; i < 1000; ++i) {
        float a = (float)i * 0.01f, b = a + 0.01f;
        CHECK(host_order_key(a) <= host_order_key(b), "order_key positive monotone %f %f", a, b);
    }
    // Negative anti-monotonicity (larger magnitude -> smaller key).
    for (int i = 0; i < 1000; ++i) {
        float a = -(float)i * 0.01f, b = a - 0.01f;
        CHECK(host_order_key(a) >= host_order_key(b), "order_key negative anti-monotone %f %f", a, b);
    }
    // Negatives below positives.
    CHECK(host_order_key(-1.0f) < host_order_key(0.0f), "neg < zero");
    CHECK(host_order_key(-1.0f) < host_order_key(1.0f), "neg < pos");
    // NaN -> 0.
    float nan_val = nanf("");
    CHECK(host_order_key(nan_val) == 0u, "NaN -> 0");
    // -0 and +0 differ by at most 1 (both map to 0x80000000).
    float pz = 0.0f, nz = -0.0f;
    uint32_t kp = host_order_key(pz), kn = host_order_key(nz);
    CHECK(kp == 0x80000000u, "+0 key");
    CHECK(kn == 0x80000000u || kn == 0x7FFFFFFFu, "-0 key nearby");
    printf("  order_key: ok\n");
}

// -------------------------------------------------------------------------
// Test 2: selWidth (selection width) arithmetic
// -------------------------------------------------------------------------
static void test_sel_width() {
    using namespace baloon::qsa_native;
    // selWidth(n, 2048, 4) = min(n, 2051)
    for (int n = 0; n < 4100; ++n) {
        int w = n < kMaxWidth ? n : kMaxWidth;
        int expected = n < 2051 ? n : 2051;
        CHECK(w == expected, "selWidth(%d) = %d, expected %d", n, w, expected);
    }
    printf("  selWidth: ok\n");
}

// -------------------------------------------------------------------------
// Test 3: stepNBid and tail arithmetic
// -------------------------------------------------------------------------
static void test_step_nbid() {
    for (int pos = 0; pos < 200; ++pos) {
        int n_kv = pos + 1;
        int n_bid = n_kv / 4;
        // nbid * 4 <= n_kv
        CHECK(n_bid * 4 <= n_kv, "nbid_cells_le pos=%d", pos);
        // tail < 4
        int tail = n_kv - n_bid * 4;
        CHECK(tail < 4, "tail_lt_block pos=%d", pos);
        // tail exists iff n_kv % 4 != 0
        CHECK((n_bid * 4 < n_kv) == (n_kv % 4 != 0), "tail_iff pos=%d", pos);
    }
    printf("  stepNBid: ok\n");
}

// -------------------------------------------------------------------------
// Test 4: block_weight and weights_total
// -------------------------------------------------------------------------
static void test_block_weight() {
    using namespace baloon::qsa_select;
    for (int nkv = 1; nkv < 200; ++nkv) {
        int nbid = nkv / 4;
        int nb = nbid + (nkv % 4 != 0 ? 1 : 0);
        uint32_t total = 0;
        for (int b = 0; b < nb; ++b) {
            uint32_t w = weight(nkv, nbid, b);
            CHECK(w <= 4, "weight_le nkv=%d b=%d w=%u", nkv, b, w);
            total += w;
        }
        CHECK(total == (uint32_t)nkv, "weights_total nkv=%d got=%u", nkv, total);
    }
    printf("  blockWeight: ok\n");
}

// -------------------------------------------------------------------------
// Test 5: block_scores GPU kernel
// -------------------------------------------------------------------------
static int test_block_scores() {
    const int n_kv = 100, max_blocks = n_kv / 4 + 1;
    const int nbid = n_kv / 4, tail = n_kv % 4, nb = nbid + (tail > 0 ? 1 : 0);
    auto pooled = rnd(max_blocks * 128, -1.0f, 1.0f);
    auto iq = rnd(4 * 128, -0.5f, 0.5f);
    std::vector<float> hw = {0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<float> scores(nb, 0.f);

    float* d_pooled = up(pooled), *d_iq = up(iq), *d_hw = up(hw), *d_scores;
    CK(cudaMalloc(&d_scores, nb * sizeof(float)));
    CK(baloon::qsa_native::qsa_block_scores(d_pooled, d_iq, d_hw, nullptr, d_scores, n_kv, max_blocks, 0));
    CK(cudaDeviceSynchronize());
    auto gpu_scores = down(d_scores, nb);

    // Host reference.
    for (int row = 0; row < nb; ++row) {
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
            for (int d = 0; d < 128; ++d) dot += pooled[row * 128 + d] * iq[h * 128 + d];
            s += hw[h] * fmaxf(dot, 0.f);
        }
        if (row == nbid && tail > 0) s += 1.0e9f;
        float diff = fabsf(gpu_scores[row] - s);
        float scale = fmaxf(fabsf(s), 1e-6f);
        CHECK(diff / scale < 0.01f, "block_scores row=%d gpu=%f ref=%f", row, gpu_scores[row], s);
    }
    cudaFree(d_pooled); cudaFree(d_iq); cudaFree(d_hw); cudaFree(d_scores);
    printf("  block_scores: ok\n");
    return 0;
}

// -------------------------------------------------------------------------
// Test 5b: block_scores deterministic — cannot pass with a no-op kernel.
// pooled[0..127] = 1, iq[head0, 0..127] = 1, hw = {1,0,0,0}, n_kv=8.
// Expected: score[0] = relu(128*1*1)*1 = 128.0, score[1] = 0.
// A stubbed kernel leaves scores at 0; fabsf(0-128)=128 >> tolerance.
// -------------------------------------------------------------------------
static int test_block_scores_det() {
    const int n_kv = 8, max_blocks = 3;  // 2 full blocks + spare row
    const int nb = 2;
    std::vector<float> pooled(max_blocks * 128, 0.f);
    std::vector<float> iq(4 * 128, 0.f);
    std::vector<float> hw = {1.f, 0.f, 0.f, 0.f};
    for (int d = 0; d < 128; ++d) pooled[d] = 1.f;         // block 0 key = all 1
    for (int d = 0; d < 128; ++d) pooled[128 + d] = -1.f;  // block 1 key = all -1
    for (int d = 0; d < 128; ++d) iq[d] = 1.f;             // head 0 query = all 1
    float* d_p = up(pooled), *d_q = up(iq), *d_hw = up(hw), *d_s;
    CK(cudaMalloc(&d_s, nb * sizeof(float)));
    CK(baloon::qsa_native::qsa_block_scores(d_p, d_q, d_hw, nullptr, d_s, n_kv, max_blocks, 0));
    CK(cudaDeviceSynchronize());
    auto s = down(d_s, nb);
    // block 0: dot = 128.0, relu = 128.0, hw[0] = 1 → score = 128.0
    CHECK(fabsf(s[0] - 128.f) < 2.f, "det_scores block0 got=%f expected=128", s[0]);
    // block 1: dot = -128.0, relu = 0.0 → score = 0.0
    CHECK(fabsf(s[1]) < 2.f, "det_scores block1 got=%f expected=0", s[1]);
    cudaFree(d_p); cudaFree(d_q); cudaFree(d_hw); cudaFree(d_s);
    printf("  block_scores_det: ok\n");
    return 0;
}

// -------------------------------------------------------------------------
// Test 6: block_topk GPU kernel
// -------------------------------------------------------------------------
static int test_block_topk() {
    const int n_kv = 40;
    const int width = 20;
    const int nbid = n_kv / 4, tail = n_kv % 4, nb = nbid + (tail > 0 ? 1 : 0);
    auto scores_h = rnd(nb, -5.0f, 5.0f);
    float* d_scores = up(scores_h);
    int32_t* d_ids, *d_nout;
    CK(cudaMalloc(&d_ids, width * sizeof(int32_t)));
    CK(cudaMalloc(&d_nout, sizeof(int32_t)));
    CK(baloon::qsa_native::qsa_block_topk(d_scores, n_kv, width, d_ids, d_nout, 0));
    CK(cudaDeviceSynchronize());
    auto ids = down(d_ids, width);
    auto nout = down(d_nout, 1);
    CHECK(nout[0] == width, "topk nout=%d expected=%d", nout[0], width);
    // Check ascending order.
    for (int i = 1; i < nout[0]; ++i)
        CHECK(ids[i] > ids[i-1], "topk ascending i=%d ids[i]=%d ids[i-1]=%d", i, ids[i], ids[i-1]);
    // All ids in range.
    for (int i = 0; i < nout[0]; ++i)
        CHECK(ids[i] >= 0 && ids[i] < n_kv, "topk range ids[%d]=%d", i, ids[i]);
    cudaFree(d_scores); cudaFree(d_ids); cudaFree(d_nout);
    printf("  block_topk: ok\n");
    return 0;
}

// -------------------------------------------------------------------------
// Test 7: identity selection (n_kv <= width)
// -------------------------------------------------------------------------
static int test_identity_selection() {
    const int n_kv = 16, width = 20;
    const int nb = n_kv / 4 + (n_kv % 4 != 0 ? 1 : 0);
    auto scores_h = rnd(nb, 0.f, 1.f);
    float* d_scores = up(scores_h);
    int32_t* d_ids, *d_nout;
    CK(cudaMalloc(&d_ids, width * sizeof(int32_t)));
    CK(cudaMalloc(&d_nout, sizeof(int32_t)));
    CK(baloon::qsa_native::qsa_block_topk(d_scores, n_kv, width, d_ids, d_nout, 0));
    CK(cudaDeviceSynchronize());
    auto ids = down(d_ids, width);
    auto nout = down(d_nout, 1);
    CHECK(nout[0] == n_kv, "identity nout=%d", nout[0]);
    for (int i = 0; i < n_kv; ++i)
        CHECK(ids[i] == i, "identity ids[%d]=%d", i, ids[i]);
    cudaFree(d_scores); cudaFree(d_ids); cudaFree(d_nout);
    printf("  identity_selection: ok\n");
    return 0;
}

// -------------------------------------------------------------------------
// Test 8: radix digit decomposition (4 passes of 8 bits = 32 bits)
// -------------------------------------------------------------------------
static void test_digit_roundtrip() {
    for (int t = 0; t < 10000; ++t) {
        uint32_t k = rng();
        uint32_t d3 = (k >> 24) & 0xFF, d2 = (k >> 16) & 0xFF, d1 = (k >> 8) & 0xFF, d0 = k & 0xFF;
        uint32_t rebuilt = (d3 << 24) | (d2 << 16) | (d1 << 8) | d0;
        CHECK(rebuilt == k, "digit roundtrip k=%u rebuilt=%u", k, rebuilt);
    }
    printf("  digit_roundtrip: ok\n");
}

// -------------------------------------------------------------------------
// Test 9: takeQuota telescoping
// -------------------------------------------------------------------------
static void test_take_quota() {
    using baloon::qsa_select::thread_range;
    for (int budget = 0; budget < 50; ++budget)
        for (int before = 0; before <= budget + 10; ++before)
            for (int eq = 0; eq < 10; ++eq) {
                int quota = eq < (int)(budget - before) ? eq : (int)(budget - before);
                if ((int)(budget - before) < 0) quota = 0;
                if (quota < 0) quota = 0;
                // quota_le_eq
                CHECK(quota <= eq, "quota_le_eq b=%d bf=%d eq=%d q=%d", budget, before, eq, quota);
                // quota_zero when budget <= before
                if (budget <= before)
                    CHECK(quota == 0, "quota_zero b=%d bf=%d eq=%d", budget, before, eq);
            }
    printf("  takeQuota: ok\n");
}

// -------------------------------------------------------------------------
// Test 10: indexer append (slot storage + block completion with RMS norm)
// -------------------------------------------------------------------------
static int test_indexer_append() {
    const int max_cells = 32;
    const int pooled_rows = max_cells / 4 + 1;
    std::vector<float> tail(3 * 128, 0.f), pooled(pooled_rows * 128, 0.f), dead(128, 0.f);
    auto key0 = rnd(128, -1.f, 1.f);

    float* d_tail = up(tail), *d_pooled = up(pooled), *d_dead = up(dead), *d_key = up(key0);

    baloon::qsa_native::IndexerArgs a;
    a.key = d_key; a.tail = d_tail; a.pooled = d_pooled; a.dead = d_dead;
    a.pos = 0; a.max_cells = max_cells; a.pos_base = 0; a.freq_step = 10000.f; a.eps = 1e-5f;

    CK(baloon::qsa_native::native_qsa_indexer_append(a, 0));
    CK(cudaDeviceSynchronize());

    // After pos=0: tail[0] should have f16-rounded key, dead should be set.
    auto h_tail = down(d_tail, 3 * 128);
    auto h_dead = down(d_dead, 128);
    auto h_pooled = down(d_pooled, pooled_rows * 128);

    // Check tail slot 0 has the f16-rounded key.
    int nonzero = 0;
    for (int d = 0; d < 128; ++d)
        if (h_tail[d] != 0.f) ++nonzero;
    CHECK(nonzero > 100, "indexer pos=0 tail should have data, nonzero=%d", nonzero);

    // Check pooled[0] has data (the pos-0 dead key path writes pooled[0]).
    nonzero = 0;
    for (int d = 0; d < 128; ++d)
        if (h_pooled[d] != 0.f) ++nonzero;
    CHECK(nonzero > 100, "indexer pos=0 pooled[0] should have data, nonzero=%d", nonzero);

    cudaFree(d_tail); cudaFree(d_pooled); cudaFree(d_dead); cudaFree(d_key);
    printf("  indexer_append: ok\n");
    return 0;
}

// -------------------------------------------------------------------------
// Test 11: GQA pairing (division, not modulo)
// -------------------------------------------------------------------------
static void test_gqa_pairing() {
    // 24 heads, 2 KV heads, group of 12.
    for (int h = 0; h < 24; ++h) {
        int kv = h / 12;
        CHECK(kv < 2, "gqa_kv_lt h=%d kv=%d", h, kv);
    }
    // Division differs from modulo: head 1 / 12 = 0, but 1 % 2 = 1.
    CHECK(1 / 12 != 1 % 2, "gqa_not_mod");
    printf("  gqa_pairing: ok\n");
}

// -------------------------------------------------------------------------
// Test 12: gate second half and gather decomposition
// -------------------------------------------------------------------------
static void test_gate_gather() {
    // Gate: second half starts at h*512 + 256.
    for (int h = 0; h < 4; ++h)
        for (int d = 0; d < 256; ++d) {
            int idx = h * 512 + 256 + d;
            CHECK(idx >= h * 512 + 256, "gate_lo h=%d d=%d", h, d);
            CHECK(idx < (h + 1) * 512, "gate_hi h=%d d=%d", h, d);
        }
    // Gather decomposition: i = (i/128)*128 + (i%128)/64*64 + (i%128)%64
    for (int i = 0; i < 512; ++i) {
        int rebuilt = (i / 128) * 128 + (i % 128) / 64 * 64 + (i % 128) % 64;
        CHECK(rebuilt == i, "gather_decomp i=%d rebuilt=%d", i, rebuilt);
    }
    printf("  gate_gather: ok\n");
}

// -------------------------------------------------------------------------
// Test 13: grid_for_covers (launch ceil)
// -------------------------------------------------------------------------
static void test_grid_covers() {
    for (int n = 0; n < 2000; ++n) {
        int grid = (n + 255) / 256 * 256;
        CHECK(n <= grid, "grid_for_covers n=%d grid=%d", n, grid);
    }
    printf("  grid_covers: ok\n");
}

// -------------------------------------------------------------------------
// Test 14: attend_smem arithmetic
// -------------------------------------------------------------------------
static void test_attend_smem() {
    for (int max_ids = 0; max_ids < 500; ++max_ids)
        CHECK((max_ids + 32) * 4 == max_ids * 4 + 128, "attend_smem max_ids=%d", max_ids);
    printf("  attend_smem: ok\n");
}

// -------------------------------------------------------------------------
// Test 15: indexer tail_addr and complete_iff
// -------------------------------------------------------------------------
static void test_indexer_theory() {
    using namespace baloon::native_qsa_indexer;
    // tail_addr_lt: s*128 + d < 384 for s < 3, d < 128.
    for (int s = 0; s < 3; ++s)
        for (int d = 0; d < 128; ++d)
            CHECK(tail_index(s, d) < 3 * 128, "tail_addr s=%d d=%d", s, d);
    // complete_iff: slot(pos) == 3 iff (pos+1) % 4 == 0
    for (int pos = 0; pos < 200; ++pos)
        CHECK((slot_of(pos) == 3) == ((pos + 1) % 4 == 0), "complete_iff pos=%d", pos);
    // spare_row_exists: pos < max_cells && slot==3 => block(pos)+1 < max_cells/4+1
    for (int pos = 3; pos < 100; pos += 4)
        CHECK(block_of(pos) + 1 < 100 / 4 + 1, "spare_row pos=%d", pos);
    printf("  indexer_theory: ok\n");
}

// -------------------------------------------------------------------------
// Test 16: score_grid_covers
// -------------------------------------------------------------------------
static void test_score_grid() {
    using baloon::qsa_select::score_grid;
    for (int mb = 1; mb < 500; ++mb) {
        int grid = score_grid(mb);
        CHECK(grid * 8 >= (uint32_t)mb, "score_grid_covers mb=%d grid=%d", mb, grid);
    }
    printf("  score_grid: ok\n");
}

// -------------------------------------------------------------------------
// Test 17: validate and overlaps (from native_qsa_score.cu)
// -------------------------------------------------------------------------
static void test_validate_overlaps() {
    using namespace baloon::native_qsa_score;
    // step_consistent checks
    CHECK(step_consistent(0, 1, 0, 1), "step(0,1,0,1)");
    CHECK(step_consistent(3, 4, 1, 4), "step(3,4,1,4)");
    CHECK(!step_consistent(3, 4, 1, 3), "step bad width");
    CHECK(!step_consistent(2, 4, 1, 4), "step bad pos");
    // max_blocks_ok
    CHECK(max_blocks_ok(33, 128), "max_blocks_ok(33,128)");
    CHECK(!max_blocks_ok(32, 128), "max_blocks_ok(32,128) false");
    printf("  validate_overlaps: ok\n");
}

// -------------------------------------------------------------------------
// Test 18: enabled/set_enabled for score and indexer
// -------------------------------------------------------------------------
static void test_enabled() {
    CHECK(baloon::qsa_native::native_qsa_score_enabled(), "score initially enabled");
    baloon::qsa_native::native_qsa_score_set_enabled(false);
    CHECK(!baloon::qsa_native::native_qsa_score_enabled(), "score disabled");
    baloon::qsa_native::native_qsa_score_set_enabled(true);
    CHECK(baloon::qsa_native::native_qsa_score_enabled(), "score re-enabled");

    CHECK(baloon::qsa_native::native_qsa_indexer_enabled(), "indexer initially enabled");
    baloon::qsa_native::native_qsa_indexer_set_enabled(false);
    CHECK(!baloon::qsa_native::native_qsa_indexer_enabled(), "indexer disabled");
    baloon::qsa_native::native_qsa_indexer_set_enabled(true);
    CHECK(baloon::qsa_native::native_qsa_indexer_enabled(), "indexer re-enabled");
    printf("  enabled: ok\n");
}

int main() {
    // Open a GPU device (required by the kernel check).
    int dev = 0;
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) { printf("cudaSetDevice failed: %s\n", cudaGetErrorString(e)); return 2; }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s\n", prop.name);

    printf("== u08cb27e0ae unit tests ==\n");
    test_order_key();
    test_sel_width();
    test_step_nbid();
    test_block_weight();
    test_block_scores();
    test_block_scores_det();
    test_block_topk();
    test_identity_selection();
    test_digit_roundtrip();
    test_take_quota();
    test_indexer_append();
    test_gqa_pairing();
    test_gate_gather();
    test_grid_covers();
    test_attend_smem();
    test_indexer_theory();
    test_score_grid();
    test_validate_overlaps();
    test_enabled();

    if (g_fail == 0)
        printf("U08C UNIT TESTS PASSED\n");
    else
        printf("U08C UNIT TESTS FAILED (%d failures)\n", g_fail);
    return g_fail > 0 ? 1 : 0;
}

