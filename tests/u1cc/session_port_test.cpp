// session_port_test.cpp - behaviour test of the session port (src/core/session.cpp) against the SessionTokenLoop
// theory.  Each check would fail if the property it names were broken in the library code.
#include "baloon/core_session_state.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <chrono>
#include <thread>

using namespace baloon::core;

static int g_fail = 0, g_pass = 0;
#define CHECK(c, what)                                                         \
    do {                                                                       \
        if (c) { ++g_pass; } else { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, what); } \
    } while (0)

struct TestReg { const char* name; void (*fn)(); TestReg* next; };
static TestReg* g_tests = nullptr;
struct AddTest { AddTest(TestReg* r) { r->next = g_tests; g_tests = r; } };
#define TEST(n) static void n(); static TestReg reg_##n{#n, n, nullptr}; static AddTest add_##n(&reg_##n); static void n()

// A small model with the real layer pattern (l % 4 == 3 is QSA) so arenas stay small.
static ModelGeometry small_geom(int layers = 8) {
    ModelGeometry g;
    g.n_embd = 64; g.n_layers = layers; g.qsa_interval = 4;
    g.gdn_s = 8; g.gdn_k_heads = 2; g.gdn_v_heads = 4; g.d_conv = 4;
    g.n_head = 4; g.n_head_kv = 2; g.head_dim = 16;
    g.hc = 4; g.n_expert = 16;
    return g;
}
struct Arena {
    std::vector<uint8_t> mem;
    SessionState s;
    Arena(const ModelGeometry& g, int64_t cells, int64_t k) {
        mem.assign((size_t)session_bytes(g, cells, k), 0xAB);
        used = session_init(g, cells, k, mem.data(), s);
    }
    uint64_t used = 0;
};

// ---- § arena size ----
TEST(session_bytes_matches_theory) {
    const ModelGeometry g = small_geom();
    const int64_t cells = 128, k = 4;
    const uint64_t gdnBuf = gdn_buffers_bytes(GdnDims{1, g.conv_channels(), g.value_dim(), g.gdn_v_heads, g.value_dim()});
    const uint64_t sf = g.gdn_s * g.gdn_v_heads * g.gdn_s + g.conv_channels() * (g.d_conv - 1);
    const uint64_t qsa = qsa_state_bytes(g, cells, true) + 1 * qsa_state_bytes(g, cells, false);   // 2 QSA layers
    const uint64_t qsaBuf = qsa_buffers_bytes(QsaDims{1, g.n_head, g.head_dim, g.n_head_kv, (uint64_t)cells});
    const uint64_t moe = moe_buffers_bytes(MoeDims{1, g.n_embd, g.n_expert, (uint64_t)k});
    const uint64_t block = block_buffers_bytes(BlockDims{1, g.n_embd, g.hc, g.n_head, g.head_dim, g.n_head_kv});
    const uint64_t ple = 9ull * g.hc * g.n_embd * 4;
    const uint64_t sum = gdnBuf + 6 * sf * 4 + qsa + qsaBuf + moe + block + ple;
    CHECK(session_bytes(g, cells, k) == (sum + 255) / 256 * 256 + 4096, "sessionBytes formula");
    CHECK(gdn_state_floats(g) == sf, "stateFloats = S*nv*S + C*(dconv-1)");
    CHECK(qsa_state_bytes(g, cells, true) > qsa_state_bytes(g, cells, false), "only the first QSA state carries RoPE");
    ModelGeometry none = g; none.qsa_interval = 0;
    CHECK(none.n_qsa_layers() == 0, "no QSA layers");
    const ModelGeometry real;
    CHECK(gdn_state_floats(real) == 128ull * 48 * 128 + 10240ull * 3, "real stateFloats");
}
TEST(session_init_carve_fits_and_is_disjoint) {
    const ModelGeometry g = small_geom();
    Arena a(g, 128, 4);
    const uint8_t* base = a.mem.data();
    const uint64_t total = a.mem.size();
    CHECK(a.used <= total, "the 256-aligned carve fits inside session_bytes (the 4096 slack covers its rounding)");
    CHECK(a.used > total - 4096 - 256, "the carve uses what session_bytes counted, not less");
    auto in = [&](const void* p, uint64_t n) { const uint8_t* q = (const uint8_t*)p; return q >= base && q + n <= base + total; };
    CHECK(in(a.s.gdn_state, 6 * gdn_state_floats(g) * 4), "GDN state block inside the arena");
    CHECK(a.s.qsa_states.size() == 2 && a.s.qsa_stage.size() == 2, "one QSA state per QSA layer");
    CHECK(a.s.qsa_stage[1].cos_tab == a.s.qsa_stage[0].cos_tab, "QSA state 1 borrows state 0's RoPE table");
    CHECK((uint8_t*)a.s.qsa_stage[0].cos_tab >= a.s.qsa_state_arena &&
          (uint8_t*)a.s.qsa_stage[0].cos_tab < a.s.qsa_state_arena + qsa_state_bytes(g, 128, true), "RoPE inside state 0");
    CHECK(a.s.R == (float*)a.s.block.at(1), "R is the block's residual region");
    CHECK(in(a.s.ple_hist, 9ull * g.hc_dim() * 4), "PLE history inside the arena");
    CHECK((uint8_t*)a.s.gdn_state + 6 * gdn_state_floats(g) * 4 <= a.s.qsa_state_arena, "GDN state before QSA states");
    CHECK((uint8_t*)a.s.block_arena < (uint8_t*)a.s.ple_hist, "PLE history carved last");
}

// ---- § GDN state slices ----
TEST(gdn_slices) {
    const ModelGeometry g;                     // real 48-layer pattern; only pointers are computed
    SessionState s;
    std::vector<float> fake(1);
    s.gdn_state = fake.data();
    const uint64_t F = gdn_state_floats(g);
    std::vector<int64_t> idx;
    for (int l = 0; l < 48; ++l) {
        s.gdn_cur_state = nullptr;
        gdn_point_at(g, l, s);
        if (g.is_qsa_layer(l)) { CHECK(s.gdn_cur_state == nullptr, "a QSA layer does not consume a GDN slot"); continue; }
        idx.push_back((int64_t)(s.gdn_cur_state - s.gdn_state) / (int64_t)F);
        CHECK((uint64_t)(s.gdn_cur_state - s.gdn_state) % F == 0, "slice i starts at i*F");
        CHECK(s.gdn_cur_conv == s.gdn_cur_state + g.gdn_s * g.gdn_v_heads * g.gdn_s, "conv after the recurrent state");
    }
    CHECK(idx.size() == 36, "36 GDN layers");
    bool strictly = true;
    for (size_t i = 0; i < idx.size(); ++i) strictly = strictly && idx[i] == (int64_t)i;
    CHECK(strictly, "GDN layers use slices 0..35 in order, all distinct");
}

// ---- § per-token staging ----
TEST(stage_token_every_head) {
    const ModelGeometry g = small_geom();
    Arena a(g, 128, 4);
    stage_token(g, 0, 7, a.s);
    stage_token(g, 5, 7, a.s);
    for (auto& q : a.s.qsa_stage) {
        CHECK(q.host_pos.size() == g.n_head, "one slot per head");
        bool all = true;
        for (int32_t p : q.host_pos) all = all && p == 12;
        CHECK(all, "every head staged at pos_base + pos (not position 0)");
        CHECK(q.host_step[0] == 5 && q.host_step[1] == 6 && q.host_step[2] == 1 && q.host_step[3] == 6,
              "step = pos, n_kv, n_kv/4, width");
    }
}

// ---- a recording layer table: the hooks log what ran, in stream order ----
#include <mutex>
struct Rec {
    std::mutex m;
    std::vector<std::string> log;
    std::vector<const float*> gdn_seen;      // per pre call: the GDN slice baked into the graph
    std::vector<int32_t> pos_seen;           // per QSA pre call: pos_dev[0] as the uploaded copy holds it
    void add(const std::string& e) { std::lock_guard<std::mutex> lk(m); log.push_back(e); }
};
static SessionTables recording_tables(Rec& r) {
    SessionTables t;
    t.pre = [&r](const SessionLayerCtx& c) {
        BlockHooks h;
        for (int i = 0; i < 5; ++i)
            h.stages.stage[i] = [&r, c, i](int l) {
                if (i == 0) {
                    std::lock_guard<std::mutex> lk(r.m);
                    r.gdn_seen.push_back(c.gdn_state);
                    if (c.stage && c.gdn_state == nullptr) r.pos_seen.push_back(c.stage->pos_dev[0]);
                }
                r.add("pre" + std::to_string(l) + "s" + std::to_string(i) + "h" + std::to_string(c.half) + "p" +
                      std::to_string(c.stage_prefix));
            };
        return h;
    };
    t.post = [&r](const SessionLayerCtx& c) {
        BlockHooks h;
        h.gr_write = [&r, c] { r.add("post" + std::to_string(c.layer)); };
        return h;
    };
    return t;
}
static std::vector<std::string> only(const std::vector<std::string>& v, const std::string& suffix) {
    std::vector<std::string> o;
    for (auto& e : v) if (e.size() >= suffix.size() && e.compare(e.size() - suffix.size(), suffix.size(), suffix) == 0) o.push_back(e);
    return o;
}

// ---- § session reset ----
TEST(session_zero_resets_everything) {
    const ModelGeometry g = small_geom();
    Arena a(g, 128, 4);                       // arena starts as 0xAB garbage
    a.s.ple_prev[0] = 5; a.s.ple_prev[1] = 6; a.s.ple_token = 7;
    std::vector<float> init(g.n_embd);
    for (size_t i = 0; i < init.size(); ++i) init[i] = 0.5f + (float)i;
    HostStream st;
    session_zero(a.s, g, init.data(), st);
    st.synchronize();
    bool bc = true;
    for (uint64_t c = 0; c < g.hc; ++c)
        for (uint64_t i = 0; i < g.n_embd; ++i) bc = bc && a.s.R[c * g.n_embd + i] == init[i];
    CHECK(bc, "R = hc copies of R_init");
    bool gz = true;
    for (uint64_t i = 0; i < 6 * gdn_state_floats(g); ++i) gz = gz && a.s.gdn_state[i] == 0.0f;
    CHECK(gz, "every GDN layer's state zeroed");
    bool qz = true;
    for (auto& q : a.s.qsa_states) for (uint64_t i = 0; i < q.bytes; ++i) qz = qz && q.base[i] == 0;
    CHECK(qz, "every QSA cache zeroed");
    bool pz = true;
    for (uint64_t i = 0; i < 9 * g.hc_dim(); ++i) pz = pz && a.s.ple_hist[i] == 0.0f;
    CHECK(pz, "PLE history zeroed");
    CHECK(a.s.ple_prev[0] == -1 && a.s.ple_prev[1] == -1 && a.s.ple_token == -1, "PLE token window all null");
    session_zero(a.s, g, nullptr, st);
    st.synchronize();
    bool rz = true;
    for (uint64_t i = 0; i < g.hc_dim(); ++i) rz = rz && a.s.R[i] == 0.0f;
    CHECK(rz, "no R_init: residual zeros");
}

// ---- § graph capture ----
TEST(capture_graph_counts) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom();
    Arena a(g, 128, 4);
    Rec r;
    std::vector<float> parts(4 * g.n_embd);
    SessionGraphs plain, split;
    std::string err;
    CHECK(session_capture(recording_tables(r), g, a.s, parts.data(), plain, err, false), "plain capture");
    CHECK(session_capture(recording_tables(r), g, a.s, parts.data(), split, err, true), "split capture");
    auto count = [](const SessionGraphs& x) {
        size_t n = x.execs.size() + x.posts.size() + x.preA.size() + x.preB.size();
        for (auto& p : x.preP) n += p.size();
        return n;
    };
    CHECK(count(plain) == 2 * 8, "pre + post per layer");
    CHECK(count(split) == 9 * 8, "pre, post, preA, preB and five prefixes per layer");
    CHECK(plain.parts_dev == parts.data(), "the parts address is baked");
    CHECK(r.log.empty(), "capture records, it does not run");
    session_graphs_free(split);
    CHECK(!split.layers_captured && split.execs.empty() && split.preP[4].empty(), "graphs freed");
}
TEST(replay_full_order_and_baked_state) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom();
    Arena a(g, 128, 4);
    Doorbell db; doorbell_init(&db); a.s.db = &db;
    Rec r;
    std::vector<float> parts(4 * g.n_embd);
    SessionGraphs gr;
    std::string err;
    CHECK(session_capture(recording_tables(r), g, a.s, parts.data(), gr, err), "capture");
    HostStream st;
    CHECK(session_replay_full(g, 3, 100, a.s, gr, st, err), "replay_full");
    st.synchronize();
    std::vector<std::string> want;
    for (int l = 0; l < 8; ++l) { want.push_back("pre" + std::to_string(l) + "s4h0p0"); want.push_back("post" + std::to_string(l)); }
    std::vector<std::string> got;
    for (auto& e : r.log) if (e.rfind("post", 0) == 0 || e.find("s4h0p0") != std::string::npos) got.push_back(e);
    CHECK(got == want, "pre[l] then post[l], layer by layer");
    CHECK(doorbell_value(&db) == 8, "each pre rings l+1: the ring ends at n_layers");
    // the baked slice: the GDN layers saw their own slices, the QSA layers none
    std::vector<const float*> gdn;
    for (auto p : r.gdn_seen) if (p) gdn.push_back(p);
    CHECK(gdn.size() == 6, "six GDN layers ran");
    bool own = true;
    for (size_t i = 0; i < gdn.size(); ++i) own = own && gdn[i] == a.s.gdn_state + i * gdn_state_floats(g);
    CHECK(own, "GDN layer i runs on slice i (baked at capture, not the last one selected)");
    // the QSA upload copies the staging at REPLAY time: the second token is seen at its own position
    CHECK(r.pos_seen.size() == 2 && r.pos_seen[0] == 103 && r.pos_seen[1] == 103, "QSA layers read pos_base + pos");
    r.pos_seen.clear();
    doorbell_reset(&db);
    CHECK(session_replay(g, 4, 100, a.s, gr, st, err), "replay");
    st.synchronize();
    CHECK(r.pos_seen.size() == 2 && r.pos_seen[0] == 104, "a later token is staged at its position, not the first");
    CHECK(only(r.log, "post7").size() == 1, "replay (pre only) launches no post");
    doorbell_free(&db);
}
TEST(split_halves_and_prefixes_ring_only_with_router) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    Arena a(g, 128, 4);
    Doorbell db; doorbell_init(&db); a.s.db = &db;
    Rec r;
    std::vector<float> parts(4 * g.n_embd);
    SessionGraphs gr;
    std::string err;
    session_capture(recording_tables(r), g, a.s, parts.data(), gr, err, true);
    HostStream st;
    graph_launch(&gr.preA[0], st); st.synchronize();
    CHECK(doorbell_value(&db) == 0, "the mixer half does not ring");
    graph_launch(&gr.preB[0], st); st.synchronize();
    CHECK(doorbell_value(&db) == 1, "the FFN+router half rings");
    doorbell_reset(&db);
    for (int k = 1; k <= 4; ++k) graph_launch(&gr.preP[k - 1][0], st);
    st.synchronize();
    CHECK(doorbell_value(&db) == 0, "prefixes 1..4 stop before the router");
    graph_launch(&gr.preP[4][0], st); st.synchronize();
    CHECK(doorbell_value(&db) == 1, "prefix 5 is the full pre");
    doorbell_free(&db);
}

// ---- a numeric layer: the router publishes, the pool answers, post combines ----
// router (pre stage 4) of layer l: ids[j] = 10*l + j, x_f = R stream 0.  pool: out[j][i] = x_f[i] + ids[j].
// post: R[i] += sum_j parts[j][i].  So R' = (1+k) R + k*10*l + k(k-1)/2: a stale parts buffer or a pool that ran on
// the previous layer's ids gives a different number.
struct NumModel {
    const ModelGeometry* g = nullptr;
    SessionState* s = nullptr;
    std::vector<int> pool_layers;            // ids[0]/10 the pool saw, in order
};
static SessionTables numeric_tables(NumModel& m) {
    SessionTables t;
    t.pre = [&m](const SessionLayerCtx& c) {
        BlockHooks h;
        h.stages.stage[4] = [&m, c](int l) {
            Doorbell* db = m.s->db;
            for (int64_t j = 0; j < m.s->k; ++j) { db->ids[j] = 10 * l + (int32_t)j; db->weights[j] = 1.0f; }
            for (uint64_t i = 0; i < m.g->n_embd; ++i) db->x_f[i] = m.s->R[i];
        };
        return h;
    };
    t.post = [&m](const SessionLayerCtx& c) {
        BlockHooks h;
        const float* parts = c.parts;
        h.gr_write = [&m, parts] {
            for (uint64_t i = 0; i < m.g->n_embd; ++i) {
                float acc = 0;
                for (int64_t j = 0; j < m.s->k; ++j) acc += parts[j * m.g->n_embd + i];
                m.s->R[i] += acc;
            }
        };
        return h;
    };
    return t;
}
static void num_pool(void* user, const float* x_f, const int32_t* ids, const float*, int64_t n, int64_t k, float* out) {
    auto* m = (NumModel*)user;
    m->pool_layers.push_back(ids[0] / 10);
    for (int64_t j = 0; j < k; ++j) for (int64_t i = 0; i < n; ++i) out[j * n + i] = x_f[i] + (float)ids[j];
}
struct DbBuf {
    Doorbell db;
    std::vector<float> x_f, w;
    std::vector<int32_t> ids;
    std::atomic<uint64_t> flag{0};
    DbBuf(uint64_t n, int64_t k) : x_f(n), w(k), ids(k) {
        doorbell_init(&db); db.flag = &flag; db.x_f = x_f.data(); db.ids = ids.data(); db.weights = w.data();
    }
    ~DbBuf() { db.flag = nullptr; doorbell_free(&db); }
};
static std::vector<float> expect_R(const ModelGeometry& g, int64_t k, float r0, int layers) {
    std::vector<float> rows;
    float r = r0;
    rows.push_back(r);
    for (int l = 0; l < layers; ++l) { r = (1 + k) * r + (float)(k * 10 * l) + (float)(k * (k - 1) / 2); rows.push_back(r); }
    (void)g;
    return rows;
}

// ---- § the doorbell loop ----
TEST(session_loop_runs_this_layers_pool_before_this_layers_post) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    for (int overlap = 1; overlap >= 0; --overlap) {
        const int64_t k = 3;
        Arena a(g, 128, k);
        DbBuf d(g.n_embd, k);
        a.s.db = &d.db;
        NumModel m{&g, &a.s, {}};
        std::vector<float> parts((size_t)(k * g.n_embd), 7.0f);   // garbage: the loop must zero it first
        SessionGraphs gr;
        std::string err;
        CHECK(session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err), "capture");
        HostStream st;
        std::vector<float> init(g.n_embd, 0.01f);
        session_zero(a.s, g, init.data(), st);
        st.synchronize();
        std::vector<float> dump(session_dump_floats(4, g.hc, g.n_embd));
        const bool ok = session_loop(g, 0, 0, a.s, gr, num_pool, nullptr, &m, overlap != 0, st, err, dump.data());
        CHECK(ok, overlap ? "overlap loop" : "synchronised loop");
        if (!ok) std::printf("  err: %s\n", err.c_str());
        const std::vector<float> want = expect_R(g, k, 0.01f, 4);
        bool rows = true;
        for (int r = 0; r <= 4; ++r) rows = rows && std::fabs(dump[(size_t)r * g.hc_dim()] - want[(size_t)r]) <= 1e-3f * std::fabs(want[(size_t)r]) + 1e-4f;
        CHECK(rows, "R after every layer = the pool's answer for THAT layer combined by THAT layer's post");
        CHECK(std::fabs(a.s.R[1] - want[4]) <= 1e-3f * want[4], "final residual");
        CHECK((m.pool_layers == std::vector<int>{0, 1, 2, 3}), "the pool of layer l ran on layer l's experts (after ring l)");
        CHECK(doorbell_value(&d.db) == 4 && gr.calls_total == 1, "rings 1..n_layers");
    }
}
TEST(session_loop_errors) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    const int64_t k = 2;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k), other(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    std::vector<float> parts((size_t)(k * g.n_embd));
    SessionGraphs gr, none;
    std::string err;
    HostStream st;
    CHECK(!session_loop(g, 0, 0, a.s, none, num_pool, nullptr, &m, true, st, err) && err.find("not captured") != std::string::npos,
          "not captured");
    session_capture(numeric_tables(m), g, a.s, parts.data(), gr, err);
    SessionLoopScratch wrong;
    CHECK(wrong.init((size_t)(k + 1) * g.n_embd * 4, err), "scratch init");
    CHECK(!wrong.init(16, err), "a scratch initialises once");
    CHECK(!session_loop(g, 0, 0, a.s, gr, num_pool, nullptr, &m, true, st, err, nullptr, &wrong) &&
          err.find("different k") != std::string::npos, "scratch sized for another k");
    // the graphs ring the doorbell they baked; polling another one sees the graph end without the ring
    a.s.db = &other.db;
    CHECK(!session_loop(g, 0, 0, a.s, gr, num_pool, nullptr, &m, true, st, err) &&
          err.find("ended without ringing") != std::string::npos, "a graph that ends without ringing is an error");
    a.s.db = nullptr;
    CHECK(!session_loop(g, 0, 0, a.s, gr, num_pool, nullptr, &m, true, st, err), "no doorbell");
}

// ---- § the whole-token graph ----
TEST(run_token_flag_protocol) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    const int64_t k = 3;
    Arena a(g, 128, k);
    DbBuf d(g.n_embd, k);
    a.s.db = &d.db;
    NumModel m{&g, &a.s, {}};
    std::vector<float> parts((size_t)(k * g.n_embd)), y_miss((size_t)(k * g.n_embd)), other((size_t)(k * g.n_embd));
    TokenGraph tg;
    std::string err;
    HostStream st;
    CHECK(!session_run_token(g, 0, 0, a.s, tg, num_pool, &m, y_miss.data(), st, err), "not captured");
    CHECK(session_capture_token(numeric_tables(m), g, a.s, parts.data(), y_miss.data(), parts.size() * 4, tg, err), "capture token");
    CHECK(tg.y_src == y_miss.data() && tg.n_layers == 4, "the staging address is baked");
    CHECK(!session_run_token(g, 0, 0, a.s, tg, num_pool, &m, other.data(), st, err) &&
          err.find("not the captured one") != std::string::npos, "a different staging buffer is refused");
    std::vector<float> init(g.n_embd, 0.02f);
    session_zero(a.s, g, init.data(), st);
    st.synchronize();
    const bool ok = session_run_token(g, 0, 0, a.s, tg, num_pool, &m, y_miss.data(), st, err);
    CHECK(ok, "run_token");
    if (!ok) std::printf("  err: %s\n", err.c_str());
    const std::vector<float> want = expect_R(g, k, 0.02f, 4);
    CHECK(std::fabs(a.s.R[0] - want[4]) <= 1e-3f * want[4], "one graph: per layer ring, pool, flag, copy, post");
    CHECK((m.pool_layers == std::vector<int>{0, 1, 2, 3}), "the pool ran after each layer's ring");
    CHECK(d.flag.load() == 4 && doorbell_value(&d.db) == 4, "flag raised to l+1 for every layer = the ring");
    CHECK(tg.calls == 1, "calls counted");
    // a graph that finishes without the ring the host waits for: captured for 2 layers, run as 4
    const ModelGeometry g2 = small_geom(4);
    ModelGeometry g_short = g2; g_short.n_layers = 2;
    Arena b(g2, 128, k);
    DbBuf d2(g2.n_embd, k);
    b.s.db = &d2.db;
    NumModel m2{&g2, &b.s, {}};
    TokenGraph tg2;
    session_capture_token(numeric_tables(m2), g_short, b.s, parts.data(), y_miss.data(), parts.size() * 4, tg2, err);
    CHECK(!session_run_token(g2, 0, 0, b.s, tg2, num_pool, &m2, y_miss.data(), st, err) &&
          err.find("never rang") != std::string::npos, "graph finished without ringing is an error, not a hang");
    CHECK(tg2.flushes > 0, "the slow ring was noticed by the 1024-spin flush check");
}

// ---- § stage prefixes ----
TEST(stage_prefixes_difference_and_restore) {
    layer_set_fused_gr(false);
    const ModelGeometry g = small_geom(4);
    Arena a(g, 128, 2);
    DbBuf d(g.n_embd, 2);
    a.s.db = &d.db;
    // stage i sleeps (i+1)*2 ms; stage 0 adds 1 to R[0]
    SessionTables t;
    SessionState* sp = &a.s;
    t.pre = [sp](const SessionLayerCtx&) {
        BlockHooks h;
        for (int i = 0; i < 5; ++i)
            h.stages.stage[i] = [sp, i](int) {
                std::this_thread::sleep_for(std::chrono::microseconds(2000 * (i + 1)));
                if (i == 0) sp->R[0] += 1.0f;
            };
        return h;
    };
    t.post = [](const SessionLayerCtx&) { return BlockHooks{}; };
    std::vector<float> parts(2 * g.n_embd);
    SessionGraphs gr, plain;
    std::string err;
    HostStream st;
    session_zero(a.s, g, nullptr, st);
    st.synchronize();
    std::vector<double> stage_ms, mixer;
    session_capture(t, g, a.s, parts.data(), plain, err, false);
    CHECK(!session_replay_stage_prefixes(g, 0, 0, a.s, plain, st, stage_ms, mixer, err), "prefixes need the split");
    CHECK(session_capture(t, g, a.s, parts.data(), gr, err, true), "split capture");
    CHECK(session_replay_stage_prefixes(g, 0, 0, a.s, gr, st, stage_ms, mixer, err), "prefixes");
    CHECK(stage_ms.size() == 5 && mixer.size() == 4, "five stages, one mixer time per layer");
    double sum = 0;
    for (double v : stage_ms) sum += v;
    // stage i costs (i+1)*2 ms per layer, 4 layers
    bool shape = true;
    for (int i = 0; i < 5; ++i) shape = shape && stage_ms[(size_t)i] > 0.6 * 8.0 * (i + 1) && stage_ms[(size_t)i] < 8.0 * (i + 1) + 15.0;
    CHECK(shape, "stage k = prefix k - prefix k-1 recovers each stage's own cost");
    CHECK(sum > 0.6 * 120.0 && sum < 120.0 + 40.0, "the stages add up to the full pre (prefix 5)");
    bool mx = true;
    for (double v : mixer) mx = mx && v > 0.6 * 12.0 && v < 12.0 + 10.0;
    CHECK(mx, "the mixer per layer is prefix 3 (stages 0..2)");
    CHECK(a.s.R[0] == 4.0f, "every prefix after the first starts from the saved residual: one +1 per layer survives");
    double ms = 0;
    CHECK(!session_replay_stage_sweep(g, 0, 0, a.s, gr, st, 6, ms, err), "sweep k must be 1..5");
    CHECK(session_replay_stage_sweep(g, 0, 0, a.s, gr, st, 2, ms, err) && ms > 0.6 * 24.0, "sweep of prefix 2");
    double mmix = 0, mffn = 0, mpost = 0;
    CHECK(session_replay_stages(g, 0, 0, a.s, gr, st, mmix, mffn, mpost, err), "stages");
    CHECK(mmix > 0.6 * 48.0 && mffn > 0.6 * 72.0, "mixer = preA (stages 0..2), FFN = preB (stages 3..4)");
}

int main() {
    // registration pushes at the front: reverse to run in file order
    std::vector<TestReg*> v;
    for (TestReg* t = g_tests; t; t = t->next) v.insert(v.begin(), t);
    for (TestReg* t : v) { const int f0 = g_fail; t->fn(); std::printf("%s %s\n", g_fail == f0 ? "PASS" : "FAIL", t->name); }
    std::printf("session_port_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
