// verify_port_test.cpp - behaviour test of the verify-window port (src/core/verify.cpp) against the
// SpeculativeVerifyWindow theory.
#include "baloon/core_verify.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using baloon::core::ModelGeometry; using baloon::core::SessionState; using baloon::core::WeightRef;
using baloon::core::session_bytes; using baloon::core::session_init;
namespace sw = baloon::core::spec_window;
using sw::Verifier; using sw::VerifyHits; using sw::VerifyTables; using sw::WindowCtx; using sw::CommitCtx;
using sw::PlanSink; using sw::plan_ptr_off; using sw::plan_i32; using sw::kStagingBlobs;

static int g_fail = 0, g_pass = 0;
#define CHECK(c, what) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, what); } } while (0)

static ModelGeometry geom() {
    ModelGeometry g;
    g.n_embd = 16; g.n_layers = 4; g.qsa_interval = 4;
    g.gdn_s = 4; g.gdn_k_heads = 1; g.gdn_v_heads = 2; g.d_conv = 4;
    g.n_head = 2; g.n_head_kv = 1; g.head_dim = 8; g.hc = 2; g.n_expert = 8;
    return g;
}
struct World {
    ModelGeometry g = geom();
    std::vector<uint8_t> mem;
    SessionState ss;
    WeightRef native_w;
    std::vector<int32_t> res;
    std::vector<uint8_t> cache;
    VerifyTables wt;
    std::vector<int> commits_seen;               // commit[0], commit[1], commit[2..] of the last commit, per layer 0
    std::vector<std::vector<int32_t>> commit_vec;
    World(int64_t cells = 64) {
        mem.assign((size_t)session_bytes(g, cells, 2), 0);
        session_init(g, cells, 2, mem.data(), ss);
        native_w.native = true;
        res.assign(64, -1);
        cache.assign(4096, 0);
        const uint64_t N = g.n_embd, HC = g.hc;
        wt.weight = [this](int64_t, const std::string&) { return &native_w; };
        // mixer + router of tokens [tb, te): x = R row (stream 0); ids = 10*layer + t (and +1); weights 1
        wt.pre = [N](const WindowCtx& c) {
            for (int t = c.tb; t < c.te; ++t) {
                for (uint64_t e = 0; e < N; ++e) c.x[t * N + e] = c.R[(size_t)t * 2 * N + e];
                c.ids[t * 2 + 0] = (int32_t)(10 * c.layer + t); c.ids[t * 2 + 1] = (int32_t)(10 * c.layer + t + 1);
                c.w[t * 2 + 0] = 1.0f; c.w[t * 2 + 1] = 1.0f;
            }
        };
        wt.hit = [](const WindowCtx&, int64_t, const uint8_t*) {};
        // combine: R row += sum of the token's k parts
        wt.post = [N](const WindowCtx& c) {
            for (int t = c.tb; t < c.te; ++t)
                for (uint64_t e = 0; e < N; ++e) c.R[(size_t)t * 2 * N + e] += c.parts[(t * 2 + 0) * N + e] + c.parts[(t * 2 + 1) * N + e];
        };
        wt.head = [](const float* R, int) { return (int32_t)std::lround(R[0]); };
        wt.commit = [this](const CommitCtx& c) {
            if (c.layer == 0) commit_vec.push_back(std::vector<int32_t>(c.commit, c.commit + 2 + c.max_t));
        };
        (void)HC;
    }
    VerifyHits hits() { VerifyHits h; h.d_res = res.data(); h.cache_base = cache.data(); h.blob = 128; return h; }
};
struct PoolLog { std::vector<std::vector<int64_t>> calls; Verifier* v = nullptr; std::vector<int64_t> staging, staging_cap; };
static void pool(void* user, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer) {
    auto* p = (PoolLog*)user;
    p->calls.push_back({layer, n_tok, ids[0]});
    if (p->v) { p->staging.push_back((int64_t)p->v->plan_sink()->staging); p->staging_cap.push_back(p->v->plan_sink()->staging_cap); }
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j)
            for (int e = 0; e < 16; ++e) out[(t * k + j) * 16 + e] = x[t * 16 + e] * 0.5f + (float)(ids[t * k + j] % 7);
}
// the same window, token by token on the host: what every post must reproduce
static std::vector<int32_t> expect(const std::vector<float>& r0, int T) {
    std::vector<int32_t> out;
    for (int t = 0; t < T; ++t) {
        float r = r0[(size_t)t];
        for (int l = 0; l < 4; ++l) {
            const int a = (10 * l + t) % 7, b = (10 * l + t + 1) % 7;
            r += (r * 0.5f + a) + (r * 0.5f + b);
        }
        out.push_back((int32_t)std::lround(r));
    }
    return out;
}

int main() {
    {   // the window reproduces the native decode path: init refuses other layer flags
        World w; std::string err; Verifier v;
        CHECK(!v.init(w.wt, w.g, w.ss, w.hits(), nullptr, 4, err) && err.find("layer flags") != std::string::npos,
              "init refuses a layer configuration the window does not reproduce");
    }
    baloon::core::layer_set_native_bf16(true); baloon::core::layer_set_fused_gr(true); baloon::core::layer_set_fused_gdn(true);
    baloon::core::layer_set_fast_attn(true); baloon::core::layer_set_fast_select(true); baloon::core::layer_set_native_flash_attn_short(false);
    // ---- init accepts 2..min(kVerifyMaxT, cpu::MAXT); the arena is the counting pass's size, 256-aligned ----
    {
        World w; std::string err;
        for (int mt : {0, 1, 9}) { Verifier v; CHECK(!v.init(w.wt, w.g, w.ss, w.hits(), nullptr, mt, err), "window outside 2..8 refused"); }
        Verifier a, b;
        CHECK(a.init(w.wt, w.g, w.ss, w.hits(), nullptr, 2, err) && b.init(w.wt, w.g, w.ss, w.hits(), nullptr, 8, err), "2 and 8 accepted");
        CHECK(a.arena_bytes() % 256 == 0 && b.arena_bytes() % 256 == 0, "every carve rounded to 256");
        CHECK(b.arena_bytes() > a.arena_bytes(), "the carve grows with max_t");
        const float* r0 = b.final_R(0); const float* r7 = b.final_R(7);
        CHECK(r7 - r0 == 7 * 2 * 16, "final_R(t) = R + t * hc * n_embd");
        VerifyHits none; Verifier c;
        CHECK(!c.init(w.wt, w.g, w.ss, none, nullptr, 4, err), "needs the VRAM expert tier");
    }
    // ---- the plan buffer layout ----
    {
        for (int64_t cap : {1, 2, 3, 16, 17}) {
            const int64_t off = plan_ptr_off(cap);
            CHECK(off % 2 == 0 && off >= 4 + (cap + 1) + 2 * cap && off <= 4 + (cap + 1) + 2 * cap + 1, "u64 region at the next even i32");
            CHECK(plan_i32(cap) == off + 4 * cap + (cap + 1) + 1, "ptr, ptr2 (2 i32 each) and start2 follow");
        }
        World w; std::string err; Verifier v;
        v.init(w.wt, w.g, w.ss, w.hits(), nullptr, 4, err);
        PlanSink* s = v.plan_sink();
        const int64_t cap = 4 * 2;
        CHECK(s->cap == cap && s->start == s->counts + 4 && s->dst == s->start + cap + 1 && s->tok == s->dst + cap, "counts | start | dst | tok");
        CHECK((int32_t*)s->ptr == s->counts + plan_ptr_off(cap) && s->ptr2 == s->ptr + cap && s->start2 == s->counts + plan_ptr_off(cap) + 4 * cap,
              "pad | ptr | ptr2 | start2");
        CHECK(s->staging_cap == kStagingBlobs, "an unsplit window owns all staging blobs");
    }
    // ---- run: limits, groups, stream order, doorbell numbers, staging halves, numerics ----
    for (int split = 0; split <= 1; ++split) {
        World w(64); std::string err; Verifier v;
        CHECK(v.init(w.wt, w.g, w.ss, w.hits(), nullptr, 5, err), "init");
        v.set_split(split != 0);
        PoolLog pl; pl.v = &v;
        int32_t toks[5] = {11, 12, 13, 14, 15}, out[5] = {0};
        CHECK(!v.run(0, toks, 0, pool, &pl, out, err) && !v.run(6, toks, 0, pool, &pl, out, err), "run accepts 1..max_t");
        CHECK(!v.run(5, toks, 60, pool, &pl, out, err) && err.find("past the context") != std::string::npos, "a window past the context is refused");
        // R rows of the window start at 1, 2, 3, ...
        float* R = const_cast<float*>(v.final_R_all());
        std::vector<float> r0 = {1, 2, 3, 4, 5};
        for (int t = 0; t < 5; ++t) for (int e = 0; e < 16; ++e) R[(size_t)t * 32 + e] = r0[(size_t)t];
        const bool ok = v.run(5, toks, 3, pool, &pl, out, err);
        CHECK(ok, split ? "split window" : "window");
        if (!ok) std::printf("  err: %s\n", err.c_str());
        const int G = v.groups(5);
        CHECK(G == (split ? 2 : 1), "two groups only when split");
        const std::vector<int32_t> want = expect(r0, 5);
        bool same = true;
        for (int t = 0; t < 5; ++t) same = same && out[t] == want[(size_t)t];
        CHECK(same, "every post combined its own group's pool answer (split = unsplit = token by token)");
        // the host loop: k = 0.. with layer k / G, group k % G, the group's rows
        bool seq = pl.calls.size() == (size_t)(4 * G);
        for (size_t k = 0; seq && k < pl.calls.size(); ++k) {
            const int64_t l = (int64_t)k / G, grp = (int64_t)k % G;
            const int64_t tb = grp == 0 ? 0 : 3, n = G == 1 ? 5 : (grp == 0 ? 3 : 2);
            seq = pl.calls[k][0] == l && pl.calls[k][1] == n && pl.calls[k][2] == 10 * l + tb;
        }
        CHECK(seq, "ring l*G+g+1 served in order: layer k/G, group k%G, group A = [0, ceil(T/2)), B the rest");
        if (split) {
            const auto& o = v.order(5);
            const std::vector<std::string> head = {"pre(0,A)", "pre(0,B)", "post(0,A)", "pre(1,A)", "post(0,B)", "pre(1,B)", "post(1,A)"};
            CHECK(o.size() >= head.size() && std::equal(head.begin(), head.end(), o.begin()), "pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B)");
            CHECK(pl.staging_cap[0] == kStagingBlobs / 2 && pl.staging_cap[1] == kStagingBlobs / 2 &&
                  pl.staging[1] - pl.staging[0] == (kStagingBlobs / 2) * 128, "a split window gives each group half the staging");
        } else {
            CHECK(pl.staging_cap[0] == kStagingBlobs, "unsplit: all staging");
        }
        // ---- commit ----
        CHECK(!v.commit(0, err) && !v.commit(6, err), "commit needs 1 <= n_keep <= last T");
        w.ss.ple_prev[0] = -1; w.ss.ple_prev[1] = -1;
        CHECK(v.commit(3, err), "commit 3");
        const std::vector<int32_t> cv = {3, 2, 3, 4, 5, -1, -1};
        CHECK(!w.commit_vec.empty() && w.commit_vec.back() == cv, "commit vector [n_keep, n_keep-1, pos0+t (t < n_keep) or -1]");
        CHECK(w.ss.ple_prev[0] == 12 && w.ss.ple_prev[1] == 13, "the PLE window holds the last two kept tokens");
    }
    // ---- flag B only rises ----
    {
        std::atomic<uint32_t> f{0};
        std::vector<std::thread> th;
        for (uint32_t i = 1; i <= 64; ++i) th.emplace_back([&f, i] { Verifier::raise_flag(&f, (i * 37) % 64 + 1); });
        for (auto& t : th) t.join();
        CHECK(f.load() == 64, "concurrent raises leave the maximum");
        Verifier::raise_flag(&f, 3);
        CHECK(f.load() == 64, "a lower raise never lowers it");
    }
    std::printf("verify_port_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
