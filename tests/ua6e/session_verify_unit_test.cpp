// session_verify_unit_test.cpp - unit ua6e71eabeb: the SessionTokenLoop and SpeculativeVerifyWindow source semantics,
// checked against the library code (src/core/session.cpp, src/core/verify.cpp).  The u1cc fixtures and checks are
// reused (their main is renamed) and run first; the checks below are the ones this unit's commits added.
#define main u1cc_session_port_main
#include "../u1cc/session_port_test.cpp"
#undef main
#include "baloon/core_verify.hpp"
#include <chrono>

using namespace baloon::core::spec_window;

// pool + hit hooks that log the host loop's events in order
struct Trace { NumModel* m; std::vector<std::string> ev; };
static void trace_pool(void* user, const float* x, const int32_t* ids, const float* w, int64_t n, int64_t k, float* out) {
    Trace* t = (Trace*)user;
    t->ev.push_back("pool" + std::to_string(ids[0] / 10));
    num_pool(t->m, x, ids, w, n, k, out);
}
static void trace_hits(void* user, HostStream&, LoopHitPhase ph, const int32_t* ids, int64_t) {
    Trace* t = (Trace*)user;
    t->ev.push_back(ph == LoopHitPhase::Launch ? "ring" + std::to_string(ids[0] / 10) : std::string("hits"));
}

// Sentence: layers run in order; per layer ring -> pool -> copy parts -> hits -> post, and post[l] precedes pre[l+1].
TEST(ua6e_loop_order_every_layer) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(8);
    const int64_t k = 2;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    Trace tr{&m, {}};
    std::vector<float> parts((size_t)(k * g.n_embd));
    SessionGraphs gr;
    std::string err;
    CHECK(session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err), "capture");
    HostStream st;
    CHECK(session_loop(g, 0, 0, a.s, gr, trace_pool, trace_hits, &tr, true, st, err), "loop");
    std::vector<std::string> want;
    for (int l = 0; l < 8; ++l) { want.push_back("ring" + std::to_string(l)); want.push_back("pool" + std::to_string(l)); want.push_back("hits"); }
    CHECK(tr.ev == want, "per layer: ring, pool (on this layer's ids), hits after the parts copy; layers 0..7 in order");
}
// Sentence: two graphs per layer in the loop, one launch for the token graph, replay = pre only, replay_full = all.
TEST(ua6e_launch_counts) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(8);
    const int64_t k = 2;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    std::vector<float> parts((size_t)(k * g.n_embd)), y((size_t)(k * g.n_embd));
    SessionGraphs gr;
    std::string err;
    HostStream st;
    session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err);
    CHECK(session_loop(g, 0, 0, a.s, gr, num_pool, nullptr, &m, true, st, err) && gr.launches == 16, "loop: 2 * n_layers");
    CHECK(session_replay(g, 0, 0, a.s, gr, st, err) && gr.launches == 8, "session_replay: the n_layers pre graphs only");
    st.synchronize();
    CHECK(session_replay_full(g, 0, 0, a.s, gr, st, err) && gr.launches == 16, "session_replay_full: pre and post");
    st.synchronize();
    TokenGraph tg;
    session_capture_token(numeric_tables(m), g, a.s, parts.data(), y.data(), y.size() * 4, tg, err);
    CHECK(session_run_token(g, 0, 0, a.s, tg, num_pool, &m, y.data(), st, err) && tg.launches == 1, "token graph: one launch");
}
// Sentence (measurements): the program prints the rate it generates tokens at.
TEST(ua6e_token_rate_printed) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(8);
    const int64_t k = 2;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    std::vector<float> parts((size_t)(k * g.n_embd));
    SessionGraphs gr;
    std::string err;
    HostStream st;
    session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err);
    SessionLoopScratch sc;
    sc.init(parts.size() * 4, err);
    const int N = 20;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (int i = 0; i < N; ++i) ok = ok && session_loop(g, i, 0, a.s, gr, num_pool, nullptr, &m, true, st, err, nullptr, &sc);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
    std::printf("session_loop: %.3f ms/token, %.1f tokens/s (host model, %d layers)\n", ms, session_token_rate(ms), 8);
    CHECK(ok && session_token_rate(ms) > 0 && session_token_rate(0) == 0, "rate = 1000 / ms_per_token");
    CHECK(session_rings_ratio(gr, 8) >= 0.0 && session_rings_ratio(gr, 8) <= 1.0, "mid-graph ring ratio within [0, 1]");
    SessionGraphs none;
    CHECK(session_rings_ratio(none, 8) == 0.0, "no calls: ratio 0");
}
// Sentence: the PLE window is the last two tokens, oldest first, -1 where none; the driver advances it per token.
TEST(ua6e_ple_window) {
    SessionState s;
    CHECK(s.ple_prev[0] == -1 && s.ple_prev[1] == -1, "start of a sequence: no predecessors");
    session_advance_ple(s, 11);
    CHECK(s.ple_prev[0] == -1 && s.ple_prev[1] == 11, "after one token (-1, t1)");
    session_advance_ple(s, 22);
    CHECK(s.ple_prev[0] == 11 && s.ple_prev[1] == 22, "after two (t1, t2)");
    session_advance_ple(s, 33);
    CHECK(s.ple_prev[0] == 22 && s.ple_prev[1] == 33 && s.ple_token == 33, "oldest drops out");
}
// Sentence: without a SessionLoopScratch the loop allocates per token; with one, once.
TEST(ua6e_scratch_allocations) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    const int64_t k = 2;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    std::vector<float> parts((size_t)(k * g.n_embd));
    SessionGraphs gr;
    std::string err;
    HostStream st;
    session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err);
    int64_t a0 = session_loop_allocs();
    for (int i = 0; i < 5; ++i) session_loop(g, i, 0, a.s, gr, num_pool, nullptr, &m, true, st, err);
    CHECK(session_loop_allocs() - a0 == 5, "no scratch: one allocation per token");
    SessionLoopScratch sc;
    a0 = session_loop_allocs();
    sc.init(parts.size() * 4, err);
    for (int i = 0; i < 5; ++i) session_loop(g, i, 0, a.s, gr, num_pool, nullptr, &m, true, st, err, nullptr, &sc);
    CHECK(session_loop_allocs() - a0 == 1, "with scratch: one allocation for all five tokens");
}
// Sentence: TokenHits::on requires every handle.
TEST(ua6e_token_hits_on) {
    TokenHits h;
    CHECK(!h.on(), "no handles: off");
    int32_t r = 0, dst = 0, cnt = 0; uint8_t b = 0; int8_t q = 0; float xs = 0, out = 0; int scratch = 0;
    h.res = &r; h.base = &b; h.slot = 64; h.dst = &dst; h.count = &cnt; h.xq = &q; h.xs = &xs; h.scratch = &scratch; h.out = &out;
    CHECK(h.on(), "every handle: on");
    h.xs = nullptr;
    CHECK(!h.on(), "without the fp32 activation scales the VRAM tier is off");
}
// SpeculativeVerifyWindow: acceptance equals greedy, n_keep range, next start, limits, union, flags, modes, rows.
TEST(ua6e_verify_window) {
    const int32_t win[4] = {5, 7, 9, 4};
    const int32_t out_all[4] = {7, 9, 4, 1};
    CHECK(accept_greedy(win, out_all, 4) == 4, "every draft equals the previous row's argmax: n_keep = T");
    const int32_t out_mid[4] = {7, 8, 4, 1};
    CHECK(accept_greedy(win, out_mid, 4) == 2, "draft 2 differs from out[1]: keep the token and one draft");
    const int32_t out_none[4] = {6, 9, 4, 1};
    CHECK(accept_greedy(win, out_none, 4) == 1, "first draft rejected: only the bonus token (plain greedy)");
    CHECK(accept_greedy(win, out_all, 1) == 1, "T = 1: n_keep = 1");
    CHECK(kVerifyMaxT == 8 && kVerifyMaxT < 9, "max window 8, slot arrays of 9");
    const int32_t res[8] = {0, -1, -1, 3, -1, -1, -1, -1};
    const int32_t ids[6] = {1, 2, 1, 4, 2, 4};   // T = 3, k = 2: misses {1, 2}, {1, 4}, {2, 4}
    CHECK(window_union_misses(ids, 1, 2, res, 8) == 2 && window_union_misses(ids, 3, 2, res, 8) == 3,
          "union of three tokens' misses is 3, below 3 x 2");
    const int32_t hit[2] = {0, 3};
    CHECK(window_union_misses(hit, 1, 2, res, 8) == 0, "resident experts are not CPU work");
    CHECK(kFlagSets == 256 && flag_index(1, 63, 1) == 255 && flag_index(0, 0, 0) == 0, "flag table 2 * 64 * 2");
    CHECK(kStagingBlobs == 16, "16 staging blobs");
    baloon::core::spec_window::Verifier v;
    CHECK(v.set_pcie_mode(0) && v.set_pcie_mode(1) && v.set_pcie_mode(2) && !v.set_pcie_mode(3) && !v.set_pcie_mode(-1),
          "PCIe modes 0, 1, 2 only");
    CHECK(pool_rows(8, 10) == 80 && payload_floats(8, 2560) == 20480, "pool rows n_tok * k, payload T * n_embd");
    CHECK(v.next_pos0() == 0, "no commit yet: next window at p0");
}

int main() {
    std::vector<TestReg*> all;
    for (TestReg* r = g_tests; r != nullptr; r = r->next) all.push_back(r);
    for (auto it = all.rbegin(); it != all.rend(); ++it) {
        const int before = g_fail;
        (*it)->fn();
        std::printf("%s %s\n", g_fail == before ? "PASS" : "FAIL", (*it)->name);
    }
    std::printf("session_verify_unit_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
