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

// ---- SpeculativeVerifyWindow end to end: sw::Verifier::init / run / commit on the host graph ------------------------------
// A window fixture: every layer weight native, an all-miss VRAM tier, and layer hooks whose head returns token + 1, so
// the greedy output after window[t] is window[t] + 1 and the accepted prefix is known in advance.
namespace sw = baloon::core::spec_window;
struct WinFix {
    ModelGeometry g = small_geom(4);
    Arena a{g, 128, 2};
    baloon::core::WeightRef wref;
    std::vector<int32_t> res;
    std::vector<uint8_t> cache;
    VerifyTables wt;
    sw::VerifyHits hits;
    std::vector<std::pair<int64_t, int64_t>> pool_calls;   // (layer, n_tok) in the order the host answered
    std::vector<int64_t> commit_layers;
    std::vector<int32_t> commit_vec;
    int pre_calls = 0, post_calls = 0;
    bool output_weight = true;
    WinFix() {
        layer_set_native_bf16(true); layer_set_fused_gr(true); layer_set_fused_gdn(true);
        layer_set_fast_attn(true); layer_set_native_flash_attn_short(false); layer_set_fast_select(true);
        wref.native = true;
        res.assign((size_t)(g.n_layers * g.n_expert), -1);
        cache.assign(64, 0);
        hits.d_res = res.data(); hits.cache_base = cache.data(); hits.blob = 64;
        wt.weight = [this](int64_t l, const std::string& nm) -> const baloon::core::WeightRef* {
            if (l < 0 && !output_weight) return nullptr;
            (void)nm; return &wref;
        };
        wt.pre = [this](const WindowCtx& c) {
            ++pre_calls;
            for (int t = c.tb; t < c.te; ++t)
                for (int64_t j = 0; j < a.s.k; ++j) { c.ids[t * a.s.k + j] = (int32_t)j; c.w[t * a.s.k + j] = 0.5f; }
        };
        wt.hit = [](const WindowCtx&, int64_t, const uint8_t*) {};
        wt.post = [this](const WindowCtx& c) {
            ++post_calls;
            for (int t = c.tb; t < c.te; ++t) c.R[(size_t)t * g.hc * g.n_embd] = (float)(c.tokens[t] + 1);
        };
        wt.head = [](const float* R_row, int) { return (int32_t)R_row[0]; };
        wt.commit = [this](const CommitCtx& c) {
            commit_layers.push_back(c.layer);
            commit_vec.assign(c.commit, c.commit + 2 + c.max_t);
        };
    }
};
static void win_pool(void* user, const float*, const int32_t*, int64_t n_tok, int64_t, float*, int64_t layer) {
    ((WinFix*)user)->pool_calls.push_back({layer, n_tok});
}

// Sentence: init refuses a window outside 2..8 tokens, a missing VRAM tier, incomplete tables and a missing output head.
TEST(ua6e_verify_init_guards) {
    std::string err;
    { WinFix f; sw::Verifier v; CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 1, err), "max_t 1 refused"); }
    { WinFix f; sw::Verifier v; CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 9, err), "max_t 9 refused"); }
    { WinFix f; sw::Verifier v; f.hits.d_res = nullptr; CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "no VRAM tier refused"); }
    { WinFix f; sw::Verifier v; f.wt.head = nullptr; CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "incomplete tables refused"); }
    { WinFix f; sw::Verifier v; f.output_weight = false;
      CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err) && err.find("output.weight") != std::string::npos, "missing output.weight refused"); }
    { WinFix f; sw::Verifier v; layer_set_fused_gr(false);
      CHECK(!v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "layer flags off the native decode path refused"); }
    { WinFix f; sw::Verifier v; CHECK(v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err) && v.arena_bytes() > 0, "valid init carves the arena"); }
}

// Sentence: run executes the recorded window, answering each layer's doorbell in order, and returns the greedy argmax per token.
TEST(ua6e_verify_run_window) {
    WinFix f; sw::Verifier v; std::string err;
    CHECK(v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "init");
    const int32_t win[4] = {10, 11, 12, 99};
    int32_t out[4] = {0, 0, 0, 0};
    CHECK(v.run(4, win, 5, win_pool, &f, out, err), "run T=4");
    CHECK(out[0] == 11 && out[1] == 12 && out[2] == 13 && out[3] == 100, "out[t] = head(R row t)");
    CHECK(v.groups(4) == 1 && (int)f.pool_calls.size() == f.g.n_layers, "unsplit: one doorbell per layer");
    bool order = true;
    for (int l = 0; l < f.g.n_layers; ++l) order = order && f.pool_calls[l].first == l && f.pool_calls[l].second == 4;
    CHECK(order, "layers answered 0..n-1, each with all T tokens");
    bool flags = true;
    for (int l = 0; l < f.g.n_layers; ++l) flags = flags && v.flag_set(0, l, 0) == 1 && v.flag_set(1, l, 0) == 1;
    CHECK(flags && v.windows == 1, "both flag phases of every layer carry window 1");
    CHECK(!v.run(0, win, 5, win_pool, &f, out, err) && !v.run(5, win, 5, win_pool, &f, out, err), "T outside 1..max_t refused");
    CHECK(!v.run(4, win, 126, win_pool, &f, out, err), "a window past the context refused");
}

// Sentence: commit keeps the accepted prefix: commit vector [n_keep, n_keep-1, pos0+t | -1], PLE window, next p0.
TEST(ua6e_verify_commit_prefix) {
    WinFix f; sw::Verifier v; std::string err;
    CHECK(v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "init");
    const int32_t win[4] = {10, 11, 12, 99};
    int32_t out[4];
    CHECK(v.run(4, win, 5, win_pool, &f, out, err), "run");
    const int keep = accept_greedy(win, out, 4);
    CHECK(keep == 3, "drafts 11, 12 match, 99 != 13: n_keep 3");
    CHECK(!v.commit(0, err) && !v.commit(5, err), "commit count outside 1..T refused");
    f.commit_layers.clear();
    CHECK(v.commit(keep, err), "commit");
    CHECK((int)f.commit_layers.size() == f.g.n_layers, "every layer replays the kept tokens");
    CHECK(f.commit_vec.size() == 6 && f.commit_vec[0] == 3 && f.commit_vec[1] == 2 && f.commit_vec[2] == 5 &&
          f.commit_vec[3] == 6 && f.commit_vec[4] == 7 && f.commit_vec[5] == -1, "commit vector [3, 2, 5, 6, 7, -1]");
    CHECK(f.a.s.ple_prev[0] == 11 && f.a.s.ple_prev[1] == 12, "PLE window holds the last two kept tokens");
    CHECK(v.next_pos0() == 8, "next window starts at p0 + n_keep");
    CHECK(v.final_R(2)[0] == 13.0f, "final_R(t) is token t's residual row");
}

// Sentence: a split window runs two token groups per layer, [0, ceil(T/2)) then [ceil(T/2), T), each its own doorbell.
TEST(ua6e_verify_split_groups) {
    WinFix f; sw::Verifier v; std::string err;
    CHECK(v.init(f.wt, f.g, f.a.s, f.hits, nullptr, 4, err), "init");
    v.set_split(true);
    const int32_t win[3] = {20, 21, 22};
    int32_t out[3];
    CHECK(v.run(3, win, 0, win_pool, &f, out, err), "run T=3 split");
    CHECK(v.groups(3) == 2 && (int)f.pool_calls.size() == 2 * f.g.n_layers, "two doorbells per layer");
    bool ok = true;
    for (int k = 0; k < 2 * f.g.n_layers; ++k)
        ok = ok && f.pool_calls[k].first == k / 2 && f.pool_calls[k].second == (k % 2 == 0 ? 2 : 1);
    CHECK(ok, "group 0 takes ceil(T/2) = 2 tokens, group 1 the remaining 1, layer by layer");
    CHECK(out[0] == 21 && out[1] == 22 && out[2] == 23, "split window gives the same greedy outputs");
    CHECK(v.flag_set(0, 0, 1) == 1 && v.flag_set(1, f.g.n_layers - 1, 1) == 1, "group 1 flags raised");
}

// Sentence: the progress flag only rises: raise_flag never lowers it, whatever order the copy engine finishes in.
TEST(ua6e_verify_flag_monotone) {
    std::atomic<uint32_t> fl{5};
    sw::Verifier::raise_flag(&fl, 3);
    CHECK(fl.load() == 5, "lower value leaves the flag");
    sw::Verifier::raise_flag(&fl, 9);
    CHECK(fl.load() == 9, "higher value raises it");
    sw::Verifier::raise_flag(&fl, 9);
    CHECK(fl.load() == 9, "equal value is a no-op");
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
