// Unit pcd6fc3b290: invariants of Gemm (prefill_gemm.hpp), Prefill and PrefillStats (core_prefill.hpp).
// Checks: Gemm validity/overflow/scratch/workspace/reference/flops laws; Prefill alloc lifecycle,
// counted_bytes==init used, chunking, stats accumulation; ExpertGrouping counting-sort properties.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include "baloon/prefill_gemm.hpp"
#include "baloon/core_prefill.hpp"

static int g_fail = 0, g_checks = 0;
#define OK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while(0)

using namespace baloon::pfgemm;
using namespace baloon::core;

// ---- Gemm validity: zero dimension → invalid ----
static void test_gemm_zero_invalid() {
    Gemm g{}; OK(!g.valid());
    g.m = 1; OK(!g.valid());
    g.n = 1; OK(!g.valid());
    g.k = 1; OK(g.valid());
    g.m = 0; OK(!g.valid());
}

// ---- Gemm round_up: rounds to tile multiples, never shrinks ----
static void test_gemm_round_up() {
    for (uint64_t a : {1u, 32u, 64u}) {
        OK(round_up(0, a) == 0);
        OK(round_up(1, a) == a);
        OK(round_up(a, a) == a);
        OK(round_up(a + 1, a) == 2 * a);
    }
    OK(round_up(65, kTileM) == 128);
    OK(round_up(64, kTileN) == 64);
    OK(round_up(33, kTileK) == 64);
}

// ---- Gemm flops = 2*m*n*k (multiply + add) ----
static void test_gemm_flops() {
    Gemm g{4, 8, 16, Elem::F32, Elem::F32};
    OK(g.valid());
    OK(g.flops() == 2ull * 4 * 8 * 16);
}

// ---- Gemm out_bytes = m*n*4 (f32 output) ----
static void test_gemm_out_bytes() {
    Gemm g{10, 20, 5, Elem::F32, Elem::F32};
    OK(g.valid());
    OK(g.out_bytes() == 10 * 20 * 4);
}

// ---- Gemm scratch: 0 when types match, >0 when they differ ----
static void test_gemm_scratch() {
    Gemm g1{64, 64, 32, Elem::F32, Elem::F32};
    OK(g1.valid() && g1.scratch_bytes() == 0);
    Gemm g2{64, 64, 32, Elem::F32, Elem::BF16};
    OK(g2.valid() && g2.scratch_bytes() > 0);
    // scratch = padM * padK * elem_bytes(w_type)
    uint64_t pm = round_up(64, kTileM), pk = round_up(32, kTileK);
    OK(g2.scratch_bytes() == pm * pk * elem_bytes(Elem::BF16));
}

// ---- Gemm workspace: tiles * kTileM * kTileN * 4 ----
static void test_gemm_workspace() {
    Gemm g{64, 64, 32, Elem::F32, Elem::F32};
    OK(g.valid());
    uint64_t tm = round_up(64, kTileM) / kTileM, tn = round_up(64, kTileN) / kTileN;
    OK(g.workspace_bytes() == tm * tn * kTileM * kTileN * 4);
}

// ---- Gemm fits: obeys scratch and workspace caps ----
static void test_gemm_fits() {
    Gemm g{64, 64, 32, Elem::F32, Elem::BF16};
    OK(g.valid());
    OK(g.fits(g.scratch_bytes(), g.workspace_bytes()));
    OK(!g.fits(g.scratch_bytes() - 1, g.workspace_bytes()));
    OK(!g.fits(g.scratch_bytes(), g.workspace_bytes() - 1));
}

// ---- Gemm reference: null pointers → false, identity-like projection ----
static void test_gemm_reference() {
    Gemm g{2, 3, 4, Elem::F32, Elem::F32};
    OK(g.valid());
    OK(!g.reference(nullptr, nullptr, nullptr));
    std::vector<float> a(2 * 4), w(3 * 4), out(2 * 3);
    // a = identity-ish, w = identity-ish: check sum_c a[t*k+c]*w[r*k+c]
    for (int i = 0; i < 8; ++i) a[i] = (float)(i + 1);
    for (int i = 0; i < 12; ++i) w[i] = (float)(i + 1);
    OK(g.reference(a.data(), w.data(), out.data()));
    // verify one element: out[0*3+0] = sum_c a[0*4+c]*w[0*4+c] = 1*1+2*2+3*3+4*4 = 30
    float expected = 1 * 1 + 2 * 2 + 3 * 3 + 4 * 4;
    OK(std::fabs(out[0] - expected) < 1e-6f);
}

// ---- Gemm overflow: huge dimensions → invalid ----
static void test_gemm_overflow() {
    Gemm g{UINT64_MAX / 2, UINT64_MAX / 2, 1, Elem::F32, Elem::F32};
    OK(!g.valid());
    Gemm g2{1ull << 40, 1ull << 40, 1ull << 40, Elem::F32, Elem::F32};
    OK(!g2.valid());
}

// ---- mul_checked: catches overflow, passes non-overflow ----
static void test_mul_checked() {
    uint64_t r = 0;
    OK(mul_checked(100, 200, &r) && r == 20000);
    OK(!mul_checked(UINT64_MAX, 2, &r));
    OK(mul_checked(0, UINT64_MAX, &r) && r == 0);
}

// ---- chunk_count: covers all tokens, zero chunk → 0 ----
static void test_chunk_count() {
    OK(chunk_count(100, 0) == 0);
    OK(chunk_count(100, 100) == 1);
    OK(chunk_count(101, 100) == 2);
    OK(chunk_count(200, 100) == 2);
    OK(chunk_count(1, 1) == 1);
    for (uint64_t m = 1; m < 300; ++m) for (uint64_t c = 1; c <= m + 10; ++c) {
        uint64_t cc = chunk_count(m, c);
        OK(cc * c >= m);
        if (cc > 1) OK((cc - 1) * c < m);
    }
}

// ---- elem_bytes: F32→4, F16/BF16→2 ----
static void test_elem_bytes() {
    OK(elem_bytes(Elem::F32) == 4);
    OK(elem_bytes(Elem::F16) == 2);
    OK(elem_bytes(Elem::BF16) == 2);
}

// ---- Prefill: counted_bytes matches init used bytes ----
static void test_prefill_counted_eq_used() {
    PrefillConfig c{};
    c.T = 64; c.n_layers = 4; c.n_embd = 128; c.hc = 2; c.attn_dim = 64; c.kv_dim = 32;
    c.n_experts = 16; c.top_k = 4; c.blob_bytes = 1024; c.dq_bytes = 512;
    Prefill p(c);
    uint64_t need = p.counted_bytes();
    OK(need > 0);
    std::vector<uint8_t> region(p.bytes_needed(), 0);
    OK(p.init(region.data(), region.size()));
    OK(p.initialized());
    OK(p.used() == need);
}

// ---- Prefill: bytes_needed = counted_bytes + 8MiB slack ----
static void test_prefill_slack() {
    PrefillConfig c{};
    c.T = 64; c.n_layers = 4; c.n_embd = 128; c.hc = 2; c.attn_dim = 64; c.kv_dim = 32;
    c.n_experts = 16; c.top_k = 4; c.blob_bytes = 1024; c.dq_bytes = 512;
    Prefill p(c);
    OK(p.bytes_needed() == p.counted_bytes() + (8ull << 20));  // 8 MiB hardcoded so the noslack mutant cannot hide
    OK(kPrefillSlackBytes == (8ull << 20));
}

// ---- Prefill: init with nullptr → owns its own buffer ----
static void test_prefill_owned_init() {
    PrefillConfig c{};
    c.T = 32; c.n_layers = 2; c.n_embd = 64; c.hc = 1; c.attn_dim = 32; c.kv_dim = 16;
    c.n_experts = 8; c.top_k = 2; c.blob_bytes = 256; c.dq_bytes = 128;
    Prefill p(c);
    OK(p.init(nullptr, 0));
    OK(p.initialized());
    OK(p.used() == p.counted_bytes());
}

// ---- Prefill: init with undersized region → false ----
static void test_prefill_undersize_fails() {
    PrefillConfig c{};
    c.T = 64; c.n_layers = 4; c.n_embd = 128; c.hc = 2; c.attn_dim = 64; c.kv_dim = 32;
    c.n_experts = 16; c.top_k = 4; c.blob_bytes = 1024; c.dq_bytes = 512;
    Prefill p(c);
    uint64_t need = p.counted_bytes();
    if (need > 0) {
        std::vector<uint8_t> small(need - 1, 0);
        OK(!p.init(small.data(), small.size()));
        OK(!p.initialized());
    }
}

// ---- Prefill: alloc_sequence round-trips through offsets ----
static void test_prefill_offsets_ascending() {
    PrefillConfig c{};
    c.T = 64; c.n_layers = 4; c.n_embd = 128; c.hc = 2; c.attn_dim = 64; c.kv_dim = 32;
    c.n_experts = 16; c.top_k = 4; c.blob_bytes = 1024; c.dq_bytes = 512;
    Prefill p(c);
    std::vector<uint8_t> region(p.bytes_needed(), 0);
    OK(p.init(region.data(), region.size()));
    const auto& seq = p.alloc_sequence();
    const auto& off = p.offsets();
    OK(seq.size() == off.size());
    // offsets must be non-decreasing: each starts at or past the end of the previous allocation
    for (size_t i = 1; i < off.size(); ++i)
        OK(off[i] >= off[i - 1]);
}

// ---- PrefillStats: run accumulates chunks, tokens, layer_calls ----
static void test_prefill_stats_accumulation() {
    PrefillConfig c{};
    c.T = 32; c.n_layers = 4; c.n_embd = 64; c.hc = 1; c.attn_dim = 32; c.kv_dim = 16;
    c.n_experts = 8; c.top_k = 2; c.blob_bytes = 256; c.dq_bytes = 128;
    Prefill p(c);
    OK(p.init(nullptr, 0));
    PrefillStats st{};
    PrefillHooks h{};  // no-op hooks
    OK(p.run(100, h, &st));
    // 100 tokens, chunk=32 → ceil(100/32)=4 chunks: 32,32,32,4
    OK(st.chunks == 4);
    OK(st.tokens == 100);
    OK(st.layer_calls == 4 * 4);  // 4 chunks × 4 layers
    OK(st.chunk_lens.size() == 4);
    uint64_t sum = 0;
    for (auto cl : st.chunk_lens) { OK(cl > 0 && cl <= 32); sum += cl; }
    OK(sum == 100);
}

// ---- PrefillStats: gdn_calls + qsa_calls == layer_calls, qsa at l%4==3 ----
static void test_prefill_stats_gdn_qsa_split() {
    PrefillConfig c{};
    c.T = 64; c.n_layers = 48; c.n_embd = 128; c.hc = 1; c.attn_dim = 64; c.kv_dim = 32;
    c.n_experts = 16; c.top_k = 4; c.blob_bytes = 1024; c.dq_bytes = 512;
    Prefill p(c);
    OK(p.init(nullptr, 0));
    PrefillStats st{};
    PrefillHooks h{};
    OK(p.run(64, h, &st));
    OK(st.gdn_calls + st.qsa_calls == st.layer_calls);
    // in 48 layers: qsa at 3,7,11,...,47 → 12 layers, gdn at the other 36
    OK(st.qsa_calls == 12);
    OK(st.gdn_calls == 36);
}

// ---- Prefill: run with 0 tokens → true, 0 chunks ----
static void test_prefill_zero_tokens() {
    PrefillConfig c{};
    c.T = 32; c.n_layers = 4; c.n_embd = 64; c.hc = 1; c.attn_dim = 32; c.kv_dim = 16;
    c.n_experts = 8; c.top_k = 2; c.blob_bytes = 256; c.dq_bytes = 128;
    Prefill p(c);
    OK(p.init(nullptr, 0));
    PrefillStats st{};
    PrefillHooks h{};
    OK(p.run(0, h, &st));
    OK(st.chunks == 0 && st.tokens == 0 && st.layer_calls == 0);
}

// ---- ExpertGrouping: counting-sort invariants ----
static void test_expert_grouping() {
    const uint32_t NE = 32, TK = 60;
    std::vector<uint32_t> experts(TK);
    for (uint32_t i = 0; i < TK; ++i) experts[i] = i % NE;
    ExpertGrouping g;
    OK(group_experts(experts, NE, g));
    // off[NE] == total pairs
    OK(g.off.size() == NE + 1);
    OK(g.off[NE] == TK);
    // off is non-decreasing
    for (uint32_t e = 0; e < NE; ++e) OK(g.off[e + 1] >= g.off[e]);
    // row[i] is inside expert's block
    for (uint32_t i = 0; i < TK; ++i) {
        uint32_t e = experts[i];
        OK(g.row[i] >= g.off[e] && g.row[i] < g.off[e + 1]);
    }
    // order lists non-empty experts ascending
    for (size_t j = 1; j < g.order.size(); ++j) OK(g.order[j] > g.order[j - 1]);
    // stage ring must be exactly 8 slots, dq ring exactly 2
    OK(kPrefillStageRing == 8);
    OK(kPrefillDqRing == 2);
    // stage_slot = j % 8, dq_slot = j % 2 (hardcoded so ring4 mutant cannot hide)
    for (size_t j = 0; j < g.order.size(); ++j) {
        OK(g.stage_slot[j] == (uint32_t)(j % 8));
        OK(g.dq_slot[j] == (uint32_t)(j % 2));
    }
}

// ---- ExpertGrouping: out-of-range expert → false ----
static void test_expert_grouping_oob() {
    std::vector<uint32_t> bad = {0, 1, 100};
    ExpertGrouping g;
    OK(!group_experts(bad, 10, g));
}

// ---- ExpertGrouping: empty → false ----
static void test_expert_grouping_zero_experts() {
    std::vector<uint32_t> v = {0};
    ExpertGrouping g;
    OK(!group_experts(v, 0, g));
}

// ---- MAXBLOB: largest element ----
static void test_maxblob() {
    OK(MAXBLOB({}) == 0);
    OK(MAXBLOB({100, 200, 50}) == 200);
    OK(MAXBLOB({1}) == 1);
}

// ---- round_bytes: 256-aligned with >=256 guard ----
static void test_round_bytes() {
    for (uint64_t x = 0; x < 2000; ++x) {
        uint64_t r = round_bytes(x);
        OK(r % 256 == 0);
        OK(r >= x + 256);
    }
}

// ---- Prefill: hooks are invoked in order (hc_read, mixer, moe, write per layer) ----
static void test_prefill_hook_order() {
    PrefillConfig c{};
    c.T = 16; c.n_layers = 2; c.n_embd = 64; c.hc = 1; c.attn_dim = 32; c.kv_dim = 16;
    c.n_experts = 4; c.top_k = 1; c.blob_bytes = 64; c.dq_bytes = 32;
    Prefill p(c);
    OK(p.init(nullptr, 0));
    struct Call { int kind; int layer; uint64_t c0; uint64_t T; };
    std::vector<Call> log;
    PrefillHooks h{};
    h.hc_read = [&](int l, uint64_t c0, uint64_t T) { log.push_back({0, l, c0, T}); };
    h.mixer   = [&](int l, uint64_t c0, uint64_t T) { log.push_back({1, l, c0, T}); };
    h.moe     = [&](int l, uint64_t c0, uint64_t T) { log.push_back({2, l, c0, T}); };
    h.write   = [&](int l, uint64_t c0, uint64_t T) { log.push_back({3, l, c0, T}); };
    PrefillStats st{};
    OK(p.run(16, h, &st));
    // 1 chunk of 16 tokens, 2 layers → 2*4=8 calls
    OK(log.size() == 8);
    for (size_t i = 0; i < log.size(); i += 4) {
        OK(log[i].kind == 0);    // hc_read
        OK(log[i + 1].kind == 1); // mixer
        OK(log[i + 2].kind == 2); // moe
        OK(log[i + 3].kind == 3); // write
        OK(log[i].layer == log[i + 1].layer);
    }
}

// ---- bf16_proj and native_proj: simple known-value check ----
static void test_proj_reference() {
    // 1 token, 1 row, 2 cols: out = w[0]*x[0] + w[1]*x[1]
    float w[] = {2.0f, 3.0f}, x[] = {4.0f, 5.0f}, out = 0;
    native_proj(w, x, 1, 1, 2, &out);
    OK(std::fabs(out - (2 * 4 + 3 * 5)) < 1e-6f);
}

int main() {
    test_gemm_zero_invalid();
    test_gemm_round_up();
    test_gemm_flops();
    test_gemm_out_bytes();
    test_gemm_scratch();
    test_gemm_workspace();
    test_gemm_fits();
    test_gemm_reference();
    test_gemm_overflow();
    test_mul_checked();
    test_chunk_count();
    test_elem_bytes();
    test_prefill_counted_eq_used();
    test_prefill_slack();
    test_prefill_owned_init();
    test_prefill_undersize_fails();
    test_prefill_offsets_ascending();
    test_prefill_stats_accumulation();
    test_prefill_stats_gdn_qsa_split();
    test_prefill_zero_tokens();
    test_expert_grouping();
    test_expert_grouping_oob();
    test_expert_grouping_zero_experts();
    test_maxblob();
    test_round_bytes();
    test_prefill_hook_order();
    test_proj_reference();
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    if (g_fail == 0) { std::printf("UNIT 25 TESTS PASSED\n"); return 0; }
    std::printf("UNIT 25 TESTS FAILED\n");
    return 1;
}

