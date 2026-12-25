// Behaviour test of src/core/session.cpp, src/core/verify.cpp and src/core/weights.cpp.
// Each block checks, on the linked library code, a property stated and proved in
// lean/u1ccad955d4/{SessionTokenLoop,SpeculativeVerifyWindow,DenseWeightLoader}.lean.
#include "baloon/core_session.hpp"
#include "baloon/core_verify.hpp"
#include "baloon/core_weights.hpp"
#include "baloon/window_verifier.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace baloon::core;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (cond) { ++g_pass; }                                                       \
        else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static uint64_t lcg(uint64_t& s) { s = s * 6364136223846793005ull + 1442695040888963407ull; return s >> 33; }

// SessionTokenLoop § arena: session_bytes, align_up default, ple_hist_bytes, regionEnd_fits.
static void test_arena() {
    CHECK(session_bytes({100, 300}) == 4608);
    CHECK(align_up(1) == 256 && align_up(256) == 256 && align_up(257) == 512);
    CHECK(align_up(17, 16) == 32);
    CHECK(ple_hist_bytes(3, 5) == 64);
    uint64_t seed = 7;
    for (int it = 0; it < 200; ++it) {
        const int n = 1 + (int)(lcg(seed) % kSessionRegions);       // 1..7 parts
        std::vector<uint64_t> parts;
        for (int i = 0; i < n; ++i) parts.push_back(1 + lcg(seed) % 5000);
        Session s;
        CHECK(session_init(s, parts, 4));
        for (int i = 0; i < n; ++i) {
            CHECK(s.off[i] % SESSION_STATE_ALIGN == 0);                   // regionOffsets_aligned
            CHECK(s.size[i] == parts[(size_t)i]);
            if (i) CHECK(s.off[i] >= s.off[i - 1] + parts[(size_t)i - 1]);
        }
        CHECK(s.off[n - 1] + parts[(size_t)n - 1] <= s.bytes);            // regionEnd_fits
        CHECK(s.arena.size() == s.bytes);
    }
    Session s;
    CHECK(!session_init(s, std::vector<uint64_t>(8, 64), 4));             // more than kSessionRegions
    CHECK(!session_init(s, {64}, 0));
    CHECK(!session_init(s, {}, 4));
}

// SessionTokenLoop § GDN/QSA classification: point_exclusive, gdnPointAt_neg, gdnBelow_strict, 36/12.
static void test_points() {
    int gdn = 0, qsa = 0, last_gdn = -1;
    for (int l = 0; l < 48; ++l) {
        const int g = gdn_point_at(l), q = qsa_point_at(l);
        CHECK((g == -1) != (q == -1));
        CHECK(is_qsa_layer(l) == (q != -1));
        if (g != -1) { CHECK(g == gdn && g > last_gdn); last_gdn = g; ++gdn; }
        if (q != -1) { CHECK(q == qsa); ++qsa; }
    }
    CHECK(gdn == 36 && qsa == 12);
    CHECK(gdn_point_at(-1) == -1 && qsa_point_at(-1) == -1 && !is_qsa_layer(-1));
}

// SessionTokenLoop § token graph: embed, layer 0..n-1, head; nothing runs before capture.
static void test_token_graph() {
    Session s;
    CHECK(session_init(s, {1024}, 6));
    CHECK(!session_run_token(s, 1));
    std::vector<int> order;
    int64_t seen_token = -1;
    CHECK(session_capture_token(
        s, [&](int64_t t) { seen_token = t; order.push_back(-1); },
        [&](int l, int stage) { CHECK(stage == 0); order.push_back(l); },
        [&]() { order.push_back(1000); }));
    CHECK(s.token_graph.nodes.size() == 6 + 2);                             // tokenNodes_length
    CHECK(session_run_token(s, 42));
    CHECK(seen_token == 42);
    std::vector<int> want = {-1, 0, 1, 2, 3, 4, 5, 1000};
    CHECK(order == want);
}

// SessionTokenLoop § doorbell loop: sessionLoop_ok, loopFrom_silent, escalate at spin_boundary.
static void test_loop() {
    std::atomic<uint64_t> word{0};
    Doorbell ring; ring.word = &word;
    const int n = 12;
    std::vector<int> consumed;
    std::thread producer([&] {
        for (uint64_t v = 1; v <= (uint64_t)n; ++v) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            word.store(v, std::memory_order_release);
        }
    });
    const bool ok = session_loop(ring, n, [&](int l) {
        CHECK(doorbell_value(&ring) >= (uint64_t)l + 1);                     // consumed only after ring l+1
        consumed.push_back(l);
    });
    producer.join();
    CHECK(ok);
    std::vector<int> want; for (int l = 0; l < n; ++l) want.push_back(l);
    CHECK(consumed == want);

    std::atomic<uint64_t> silent{0};
    Doorbell quiet; quiet.word = &silent;
    int calls = 0;
    CHECK(!session_loop(quiet, 3, [&](int) { ++calls; }, 5000));            // silent doorbell
    CHECK(calls == 0);

    uint64_t esc_calls = 0;
    CHECK(!session_loop(quiet, 3, [&](int) { ++calls; }, UINT64_MAX, [&] { ++esc_calls; return false; }));
    CHECK(esc_calls == 1 && calls == 0);                                    // gave up at the first boundary
    CHECK(spin_boundary(1023) && !spin_boundary(1022) && spin_boundary(2047));

    std::atomic<uint64_t> partial{1};
    Doorbell half; half.word = &partial;
    std::vector<int> got;
    CHECK(!session_loop(half, 3, [&](int l) { got.push_back(l); }, 3000));
    CHECK(got.size() == 1 && got[0] == 0);                                  // layer 1 never rang
    CHECK(!session_loop(ring, 0, nullptr));                                 // sessionLoop_rejects_empty
}

// SessionTokenLoop § stage prefixes: stage_token guards, replay of all five prefixes, stage_diffs.
static void test_stages() {
    Session s;
    CHECK(session_init(s, {512}, 3));
    CHECK(!stage_token(s, 7, 1));                                           // not captured yet
    std::vector<int> stage_of;
    CHECK(session_capture(s, [&](int, int k) { stage_of.push_back(k); }, 3));
    CHECK(!stage_token(s, 7, 0) && !stage_token(s, 7, 6));                  // stageToken_rejects_zero/six
    for (int k = 1; k <= kSessionPrefixes; ++k) {
        stage_of.clear();
        CHECK(stage_token(s, 7, k));                                        // replay_ok_stage_ok
        CHECK(stage_of.size() == 3 && stage_of[0] == k && s.token == 7);
    }
    int64_t t = 0;
    s.clock_ns = [&] { return t += 10; };
    std::vector<int64_t> p;
    CHECK(session_replay_stage_prefixes(s, p) && p.size() == (size_t)kSessionPrefixes);
    const std::vector<int64_t> d = stage_diffs({3, 5, 9, 10, 14});
    int64_t sum = 0; for (int64_t x : d) sum += x;
    CHECK(d.size() == 5 && d[0] == 3 && sum == 14);                         // prefixDiff_total
}

// SpeculativeVerifyWindow: record_window guard/reset, capture schedule, raise_flag, flag after run.
static void test_verifier() {
    Verifier v;
    Verifier::Config c; c.max_t = 8; c.n_layers = 4; c.groups = 2; c.row_floats = 4;
    CHECK(v.init(c));
    const int32_t toks[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(!v.record_window(toks, 0) && !v.record_window(toks, 9));          // recordWindow bounds
    CHECK(v.record_window(toks, 5) && v.T() == 5 && v.flag() == 0);
    CHECK(v.capture());
    const auto& sch = v.schedule();
    CHECK(sch.size() == 8);                                                 // schedule_length
    for (uint64_t k = 0; k < sch.size(); ++k) {
        CHECK(sch[k].ring == k + 1);                                        // schedule_ring
        CHECK(sch[k].layer == k / 2 && sch[k].group == k % 2 && sch[k].layer < 4);
        CHECK(baloon::winv::ring_of(sch[k].layer, sch[k].group, 2) == baloon::winv::ring_of_k(k));   // ringOf_eq_ringOfK
    }
    uint32_t last = 0;
    const uint64_t n = v.run([&](const Verifier::Step& s) { CHECK(v.flag() == last); last = (uint32_t)s.ring; });
    CHECK(n == 8 && v.flag() == 8);                                         // flag_after_full_run
    v.raise_flag(3);
    CHECK(v.flag() == 8);                                                   // raiseFlag_stale
    v.raise_flag(11);
    CHECK(v.flag() == 11);                                                  // raiseFlag_ge_new
    uint8_t blob[16] = {};
    CHECK(v.fetch_dma(blob, 16) && v.fetches() == 1 && v.staged_bytes() == 16);
    CHECK(v.record_window(toks, 3));
    CHECK(v.flag() == 0 && v.fetches() == 0 && v.staged_bytes() == 0);      // recordWindow_resets
    CHECK(v.publish_plan(1, 1, {5, 6}) && v.flag() == baloon::winv::ring_of(1, 1, 2));
    Verifier bad;
    Verifier::Config bc = c; bc.groups = 3;
    CHECK(!bad.init(bc) && !bad.record_window(toks, 2));
}

// DenseWeightLoader § segment conversion chunks: step rounding, reads cover, never split, widen = 2x.
static void test_convert() {
    std::vector<uint8_t> src(64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(i * 7 + 3);
    std::vector<std::pair<uint64_t, uint64_t>> reads;
    WReader rd = [&](uint64_t off, uint64_t n, uint8_t* buf) {
        if (off + n > src.size()) return false;
        reads.push_back({off, n});
        std::memcpy(buf, src.data() + off, (size_t)n);
        return true;
    };
    std::vector<uint8_t> dst(256, 0xEE);

    WSeg cp; cp.src_bytes = 10; cp.dst_bytes = 10; cp.conv = WConv::Copy;
    CHECK(convert_segment(cp, rd, dst.data(), dst.size(), 4) == 10);
    CHECK(std::memcmp(dst.data(), src.data(), 10) == 0);
    std::vector<std::pair<uint64_t, uint64_t>> want = {{0, 4}, {4, 4}, {8, 2}};
    CHECK(reads == want);

    // f16 halves: 1.0, -2.0, 0.5, 0 → widen with chunk 7 (step 6): reads (0,6),(6,2).
    const uint16_t h[4] = {0x3C00, 0xC000, 0x3800, 0x0000};
    std::memcpy(src.data(), h, 8);
    reads.clear();
    WSeg wd; wd.src_bytes = 8; wd.dst_bytes = 16; wd.conv = WConv::WidenF16;
    CHECK(convert_segment(wd, rd, dst.data(), dst.size(), 7) == 16);        // widen_out_total
    uint64_t covered = 0;
    for (size_t i = 0; i < reads.size(); ++i) {
        CHECK(reads[i].first == covered);                                   // contiguous
        CHECK(reads[i].second % 2 == 0 && reads[i].second <= 6);            // whole elements, <= step
        covered += reads[i].second;
    }
    CHECK(covered == 8);                                                    // segReads_cover
    float f[4]; std::memcpy(f, dst.data(), 16);
    CHECK(f[0] == 1.0f && f[1] == -2.0f && f[2] == 0.5f && f[3] == 0.0f);

    // Bf16High with chunk 3: step rounds 0 up to the group, 4.
    const float x[3] = {1.0f, -3.5f, 0.15625f};
    std::memcpy(src.data(), x, 12);
    reads.clear();
    WSeg bh; bh.src_bytes = 12; bh.dst_bytes = 6; bh.conv = WConv::Bf16High;
    CHECK(convert_segment(bh, rd, dst.data(), dst.size(), 3) == 6);
    CHECK(reads.size() == 3 && reads[0].second == 4);                       // convStep .bf16High 3 = 4
    uint16_t o[3]; std::memcpy(o, dst.data(), 6);
    CHECK(o[0] == 0x3F80 && o[1] == 0xC060 && o[2] == 0x3E20);

    WSeg odd = wd; odd.src_bytes = 7; odd.dst_bytes = 12;
    CHECK(convert_segment(odd, rd, dst.data(), dst.size(), 7) == UINT64_MAX);   // would split an element
    WSeg over = cp; over.dst_off = 250;
    CHECK(convert_segment(over, rd, dst.data(), dst.size(), 4) == UINT64_MAX);  // past dst_cap
    CHECK(convert_segment(cp, rd, dst.data(), dst.size(), 0) == UINT64_MAX);    // chunk 0
}

int main() {
    test_arena();
    test_points();
    test_token_graph();
    test_loop();
    test_stages();
    test_verifier();
    test_convert();
    std::printf("core_session_verify_weights: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
