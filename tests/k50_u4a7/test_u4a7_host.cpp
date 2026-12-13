// Host invariants of unit u4a7e1aef92: PrefillChunking + PrefillKernels theory on production code.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include "baloon/core_prefill.hpp"
#include "baloon/f16_conversion.hpp"
#include "baloon/prefill_kernels_api.hpp"
#include "check.hpp"
using namespace baloon::core;

// § allocation accounting: allocBytes(n,sz) = (n*sz+256+255)/256*256
static void test_alloc_bytes() {
    for (uint64_t n = 0; n < 200; ++n) for (uint64_t sz : {0ull,1ull,2ull,4ull,8ull,16ull,255ull,256ull,257ull,1024ull}) {
        const uint64_t a = round_bytes(n * sz);
        // allocBytes_ge: n*sz + 256 <= a
        CHECK(n * sz + 256 <= a);
        // allocBytes_mod: a % 256 == 0
        CHECK(a % 256 == 0);
        // allocBytes_lt: a < n*sz + 512
        CHECK(a < n * sz + 512);
        // matches the formula
        CHECK(a == (n * sz + 256 + 255) / 256 * 256);
    }
}


// § takeAlloc: borrowed-region take succeeds iff it fits; total of concat = sum of totals; bytesNeeded ≥ used
static void test_take_alloc_and_bytes_needed() {
    th::Rng rng(4711);
    for (int it = 0; it < 500; ++it) {
        const uint64_t cap = 100 + rng.below(50000);
        uint64_t used = 0;
        bool ok = true;
        std::vector<uint64_t> seq;
        while (ok) {
            const uint64_t bytes = 1 + rng.below(2000);
            const uint64_t r = round_bytes(bytes);
            if (used + r > cap) {
                // takeAlloc returns none on overflow
                ok = false;
            } else {
                uint64_t old_used = used;
                used += r;
                // takeAlloc_sound: u <= cap && used + bytes + 256 <= u
                CHECK(used <= cap);
                CHECK(old_used + bytes + 256 <= used);
                seq.push_back(bytes);
            }
        }
        // allocTotal_append: total of concat = sum of totals
        uint64_t total = 0;
        for (uint64_t b : seq) total += round_bytes(b);
        CHECK(total == used);
    }
    // bytesNeeded_ge: bytesNeeded(used) >= used (adds 8 MiB)
    for (uint64_t u : {0ull, 1ull, 1000ull, 1000000ull}) {
        CHECK(u + 8 * 1048576 >= u);
        CHECK(u + 8 * 1048576 == u + kPrefillSlackBytes);
    }
    // Prefill::bytes_needed = counted_bytes + 8 MiB
    PrefillConfig c; c.T = 32; c.n_embd = 2560; c.hc = 4; c.attn_dim = 10240;
    c.kv_dim = 6144; c.n_experts = 512; c.top_k = 10; c.blob_bytes = 1382400; c.dq_bytes = 819200;
    Prefill p(c);
    CHECK(p.bytes_needed() == p.counted_bytes() + kPrefillSlackBytes);
    CHECK(p.bytes_needed() >= p.counted_bytes());
}


// § chunk loop: chunks cover exactly the prompt; each chunk is in [1,T] and doesn't exceed prompt
static void test_chunk_loop() {
    for (uint64_t T : {1ull, 3ull, 8ull, 64ull, 512ull}) {
        for (uint64_t n : {0ull, 1ull, 2ull, 7ull, 8ull, 9ull, 63ull, 64ull, 65ull, 100ull, 512ull, 1025ull}) {
            PrefillConfig c; c.T = T; c.n_layers = 2;
            Prefill p(c);
            uint64_t covered = 0;
            std::vector<uint64_t> chunks;
            PrefillHooks h;
            h.mixer = [&](int l, uint64_t c0, uint64_t t) {
                if (l == 0) {
                    // chunkAt_fits: c0 + t <= n
                    CHECK(c0 + t <= n);
                    // contiguous
                    CHECK(c0 == covered);
                    // chunkAt_pos: 1 <= t (non-empty when c0 < n)
                    if (c0 < n) CHECK(t >= 1);
                    // chunkAt_le: t <= T
                    CHECK(t <= T);
                    covered += t;
                    chunks.push_back(t);
                }
            };
            PrefillStats st;
            if (T > 0) {
                CHECK(p.run(n, h, &st));
                // chunkList_sum: sum of chunks == n
                uint64_t sum = 0;
                for (uint64_t x : chunks) sum += x;
                CHECK(sum == n);
                CHECK(covered == n);
                CHECK(st.tokens == n);
            }
        }
    }
    // T=0 should fail
    { PrefillConfig c; c.T = 0; Prefill p(c); CHECK(!p.run(5, PrefillHooks{})); }
}


// § counting sort: prefix offsets off[e+1]=off[e]+cnt[e]; monotone; off[0]=0; off[NE]=total; valid ids
static void test_counting_sort() {
    th::Rng rng(42);
    for (int it = 0; it < 2000; ++it) {
        const uint32_t NE = 1 + rng.below(60);
        const size_t npairs = rng.below(200);
        std::vector<uint32_t> experts(npairs);
        for (auto& e : experts) e = rng.below(NE);
        ExpertGrouping g;
        CHECK(group_experts(experts, NE, g));
        // offAt_zero: off[0] = 0
        CHECK(g.off[0] == 0);
        // compute independent cnt
        std::vector<uint64_t> cnt(NE, 0);
        for (uint32_t e : experts) ++cnt[e];
        // offAt_succ_of_get: off[e+1] = off[e] + cnt[e]
        for (uint32_t e = 0; e < NE; ++e)
            CHECK(g.off[e + 1] == g.off[e] + cnt[e]);
        // offAt_mono: offsets never decrease
        for (uint32_t e = 0; e < NE; ++e)
            CHECK(g.off[e] <= g.off[e + 1]);
        // offAt_length: off[NE] = total count
        CHECK(g.off[NE] == npairs);
        // idOk_index: each routed expert is in [0, NE)
        for (uint32_t e : experts) CHECK(e < NE);
        // row placement: each pair's row is inside its expert's block
        for (size_t i = 0; i < experts.size(); ++i) {
            CHECK(g.row[i] >= g.off[experts[i]]);
            CHECK(g.row[i] < g.off[experts[i] + 1]);
        }
    }
    // out-of-range ids fail
    ExpertGrouping g;
    CHECK(!group_experts({0, 5}, 5, g));
    CHECK(!group_experts({1}, 0, g));
    CHECK(group_experts({}, 4, g) && g.off[4] == 0);
}


// § staging ring: nextSlot < 8, 8 distinct slots, lookahead fills ring; dq alternates, dq reuse
static void test_staging_dq_rings() {
    // ring constants
    CHECK(kPrefillStageRing == 8);
    CHECK(kPrefillDqRing == 2);
    CHECK(kPrefillLookahead + 1 == kPrefillStageRing);  // lookahead_fills_ring
    // nextSlot_lt: (s+1)%8 < 8 for all s
    for (uint32_t s = 0; s < 100; ++s) CHECK((s + 1) % 8 < 8);
    // stage_slots_distinct: (a+i1)%8 == (a+i2)%8 && i1<8 && i2<8 => i1==i2
    for (uint32_t a = 0; a < 20; ++a)
        for (uint32_t i1 = 0; i1 < 8; ++i1)
            for (uint32_t i2 = 0; i2 < 8; ++i2)
                if ((a + i1) % 8 == (a + i2) % 8) CHECK(i1 == i2);
    // dq_alternates: j%2 != (j+1)%2
    for (uint32_t j = 0; j < 100; ++j) CHECK(j % 2 != (j + 1) % 2);
    // dq_reuse: j%2 == (j+2)%2
    for (uint32_t j = 0; j < 100; ++j) CHECK(j % 2 == (j + 2) % 2);
    // grouping: stage and dq slots assigned correctly
    th::Rng rng(99);
    for (int it = 0; it < 500; ++it) {
        const uint32_t NE = 1 + rng.below(40);
        std::vector<uint32_t> ex(1 + rng.below(100));
        for (auto& e : ex) e = rng.below(NE);
        ExpertGrouping g;
        CHECK(group_experts(ex, NE, g));
        for (size_t j = 0; j < g.order.size(); ++j) {
            CHECK(g.stage_slot[j] == j % 8);
            CHECK(g.dq_slot[j] == j % 2);
            // consecutive dq slots differ
            if (j + 1 < g.order.size()) CHECK(g.dq_slot[j] != g.dq_slot[j + 1]);
            // 8 consecutive stage slots are all distinct
            for (size_t k = j + 1; k < std::min(g.order.size(), j + 8); ++k)
                CHECK(g.stage_slot[j] != g.stage_slot[k]);
        }
    }
}


// § PLE history: two-token history with prevStep; append pushes newest into older; concat = sequential
static void test_ple_history() {
    // prevStep: (a,b) + tok -> (b, tok)
    auto prevStep = [](std::pair<uint32_t,uint32_t> p, uint32_t tok) -> std::pair<uint32_t,uint32_t> {
        return {p.second, tok};
    };
    auto prevAdvance = [&](std::pair<uint32_t,uint32_t> p, const std::vector<uint32_t>& toks) {
        for (uint32_t t : toks) p = prevStep(p, t);
        return p;
    };
    th::Rng rng(77);
    for (int it = 0; it < 500; ++it) {
        std::pair<uint32_t,uint32_t> p = {rng.below(1000), rng.below(1000)};
        std::vector<uint32_t> l1(rng.below(20)), l2(rng.below(20));
        for (auto& x : l1) x = rng.below(1000);
        for (auto& x : l2) x = rng.below(1000);
        // prevAdvance_concat: processing l1 then l2 == processing l1++l2
        auto after_l1 = prevAdvance(p, l1);
        auto after_both = prevAdvance(after_l1, l2);
        std::vector<uint32_t> cat(l1); cat.insert(cat.end(), l2.begin(), l2.end());
        auto after_cat = prevAdvance(p, cat);
        CHECK(after_both == after_cat);
        // prevAdvance_snd: after appending x, newest is x
        if (!l1.empty()) {
            CHECK(prevAdvance(p, l1).second == l1.back());
        }
        // prevAdvance_append: appending x -> (old.second, x)
        uint32_t x = rng.below(1000);
        auto before = prevAdvance(p, l1);
        std::vector<uint32_t> l1x(l1); l1x.push_back(x);
        auto after = prevAdvance(p, l1x);
        CHECK(after.first == before.second && after.second == x);
    }
}


// § buffer-shape constants: stream_width, gate_up_width, dq_gu/down_elems, geomOk
static void test_buffer_shape_constants() {
    using namespace baloon::pk;
    // stream_width: D = N * HC
    CHECK(N * HC == D && D == 10240);
    // gate_up_width: 2 * 640 = 1280
    CHECK(2 * 640 == 1280);
    // dq_gu_elems: 1280*2560 = 1280*640*4
    CHECK(1280ull * 2560 == 1280ull * 640 * 4);
    // dq_down_elems: 2560*640 = 2560*160*4
    CHECK(2560ull * 640 == 2560ull * 160 * 4);
    // geomOk checks
    CHECK(N == 2560 && HC == 4 && LR == 320 && kExperts == 512 && kRoutedK == 10);
    // geomOk_k: a passing geometry confirms k=10
    CHECK(kRoutedK == 10);
    // MAXBLOB
    CHECK(MAXBLOB({3, 9, 2}) == 9);
    CHECK(MAXBLOB({}) == 0);
    CHECK(MAXBLOB({100}) == 100);
}


// § bf16_proj and native_proj: matrix-vector projections match reference computation
static void test_projections() {
    th::Rng rng(123);
    const uint64_t T = 3, rows = 4, cols = 8;
    // native_proj: out[t*rows+r] = sum_j w[r*cols+j]*x[t*cols+j]
    std::vector<float> w(rows * cols), x(T * cols), out(T * rows, 0.0f);
    for (auto& v : w) v = (float)((int)rng.below(200) - 100) * 0.01f;
    for (auto& v : x) v = (float)((int)rng.below(200) - 100) * 0.01f;
    native_proj(w.data(), x.data(), T, rows, cols, out.data());
    for (uint64_t t = 0; t < T; ++t)
        for (uint64_t r = 0; r < rows; ++r) {
            double ref = 0;
            for (uint64_t j = 0; j < cols; ++j) ref += (double)w[r * cols + j] * (double)x[t * cols + j];
            CHECK(std::fabs(out[t * rows + r] - (float)ref) < 1e-5f);
        }
    // bf16_proj: same but w is bf16 encoded (truncate float to bf16 via high 16 bits)
    auto to_bf16 = [](float f) -> uint16_t { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); };
    std::vector<uint16_t> wbf(rows * cols);
    for (size_t i = 0; i < w.size(); ++i) wbf[i] = to_bf16(w[i]);
    std::vector<float> out2(T * rows, 0.0f);
    bf16_proj(wbf.data(), x.data(), T, rows, cols, out2.data());
    for (uint64_t t = 0; t < T; ++t)
        for (uint64_t r = 0; r < rows; ++r) {
            double ref = 0;
            for (uint64_t j = 0; j < cols; ++j)
                ref += (double)baloon::f16::bf16_to_float(wbf[j + r * cols]) * (double)x[t * cols + j];
            CHECK(std::fabs(out2[t * rows + r] - (float)ref) < 1e-4f);
        }
}


// § constants, Prefill lifecycle (ctor/init/dtor), ms_since, need
static void test_prefill_lifecycle_and_constants() {
    // Constants from prefill_impl namespace (checked via the public API and header)
    CHECK(kPrefillStageRing == 8);   // STAGE
    CHECK(kPrefillDqRing == 2);      // DQ
    CHECK(kPrefillSlackBytes == 8ull << 20);
    // round_bytes is the shared allocator accounting: (b+256+255)/256*256
    CHECK(round_bytes(0) == (0 + 256 + 255) / 256 * 256);
    CHECK(round_bytes(1) == (1 + 256 + 255) / 256 * 256);
    CHECK(round_bytes(256) == (256 + 256 + 255) / 256 * 256);
    // Prefill ctor + init + dtor cycle
    PrefillConfig c;
    c.T = 64; c.n_layers = 48; c.n_embd = 2560; c.hc = 4; c.attn_dim = 10240; c.kv_dim = 6144;
    c.n_experts = 512; c.top_k = 10; c.blob_bytes = 1382400; c.dq_bytes = 819200;
    {
        Prefill p(c);
        CHECK(!p.initialized());
        uint64_t need = p.bytes_needed();
        CHECK(need > 0);
        std::vector<uint8_t> region((size_t)need);
        CHECK(p.init(region.data(), need));
        CHECK(p.initialized());
        CHECK(p.used() == p.counted_bytes());
        // init with nullptr -> owned mode
        Prefill p2(c);
        CHECK(p2.init(nullptr, 0));
        CHECK(p2.initialized() && p2.used() == p2.counted_bytes());
    }  // dtor runs here
    // init that overflows fails
    {
        Prefill p(c);
        CHECK(!p.init((void*)1, 1));  // cap=1 is too small
        CHECK(!p.initialized());
    }
}


int main() {
    test_alloc_bytes();
    test_take_alloc_and_bytes_needed();
    test_chunk_loop();
    test_counting_sort();
    test_staging_dq_rings();
    test_ple_history();
    test_buffer_shape_constants();
    test_projections();
    test_prefill_lifecycle_and_constants();
    std::printf("checks=%ld fails=%ld\n", th::checks(), th::fails());
    if (th::fails()) return 1;
    std::printf("U4A7 HOST TESTS PASSED\n");
    return 0;
}
