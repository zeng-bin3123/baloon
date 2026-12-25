// src/core/verify.cpp - the speculative-decode verify window (port of the reference src/core/verify.cpp).
// One arena carved by a two-pass bump allocator; a T-token window recorded once per T, optionally split into two token
// groups that interleave the CPU experts of one group with the GPU mixers of the other; a per-(layer, group) doorbell
// the host pool answers; and a commit that keeps only the first n_keep accepted tokens' recurrent / indexer / PLE state.
// Streams and graphs are HostStream / HostGraph (core_session.hpp); the layer's kernels are the VerifyTables hooks.
#include "baloon/core_verify.hpp"
#include "baloon/qsa_cache_step.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace baloon {
namespace core {
namespace spec_window {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("BALOON_VERIFY_DEBUG") != nullptr;
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

// Every request rounded up to 256 bytes.  With a null base it only counts; over the arena it hands out pointers at the
// same offsets, so a counting pass and a real pass of the same carve agree.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*)(base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// Host memory the device reads in place (mapped pinned in the reference): here host and device pointer are one.
bool mapped(std::vector<std::vector<uint8_t>>& blocks, size_t bytes, void** h, void** d) {
    blocks.emplace_back(bytes, (uint8_t)0);
    *h = blocks.back().data();
    *d = *h;
    return *h != nullptr;
}

qsa_cs::QsaShapes shapes_of(const ModelGeometry& g) {
    qsa_cs::QsaShapes s = qsa_cs::qsa_real_shapes();
    s.n_head = (int)g.n_head;
    s.n_head_kv = (int)g.n_head_kv;
    s.head_dim = (int)g.head_dim;
    return s;
}

const WeightRef* need(const VerifyTables& wt, int64_t layer, const char* name, std::string& err) {
    const WeightRef* w = wt.weight ? wt.weight(layer, name) : nullptr;
    if (w == nullptr) err = "verify layer " + std::to_string(layer) + ": " + name + " is missing";
    return w;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w != nullptr && w->native) return true;
    err = "verify: " + name + " is not a native-format tensor (the window runs the native decode path)";
    return false;
}

// The device side of a flag wait (reference wait_flag_ge).  A device would stall; the host model gives up after the
// run's own 20 s limit plus a margin so a failed window cannot wedge the stream worker.
void wait_flag_ge(const std::atomic<uint32_t>* f, uint32_t v) {
    const auto t0 = Clock::now();
    while (f->load(std::memory_order_acquire) < v) {
        __builtin_ia32_pause();
        if (Clock::now() - t0 > std::chrono::seconds(25)) return;
    }
}

}  // namespace

Verifier::~Verifier() {
    if (cs_) cs_->synchronize();
    if (copy_) copy_->synchronize();
}

bool Verifier::init(const VerifyTables& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    if (g.n_layers > kFlagLayers) {
        err = "verify: the flag table holds " + std::to_string(kFlagLayers) + " layers";
        return false;
    }
    if (max_t < 2 || max_t > kVerifyMaxT || max_t > kCpuMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(std::min(kVerifyMaxT, kCpuMaxT)) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)";
        return false;
    }
    if (!layer_verify_compatible(true, true)) {
        err = "verify: the layer flags differ from the native decode path the window reproduces";
        return false;
    }
    if (!wt.pre || !wt.post || !wt.hit || !wt.head || !wt.commit) { err = "verify: incomplete layer tables"; return false; }
    if (need(wt, -1, "output.weight", err) == nullptr) return false;

    const uint64_t T = (uint64_t)max_t, N = g.n_embd, HC = g.hc, K = (uint64_t)ss.k, NH = g.n_head;
    const uint64_t HS = (uint64_t)kPleHist * g.hc_dim();
    bool ok = mapped(mapped_blocks_, T * 4, (void**)&h_tok_, (void**)&h_tok_) &&
              mapped(mapped_blocks_, T * 4 * 4, (void**)&h_step_, (void**)&h_step_) &&
              mapped(mapped_blocks_, T * NH * 4, (void**)&h_pos_, (void**)&h_pos_) &&
              mapped(mapped_blocks_, (2 + T) * 4 + 16, (void**)&h_commit_, (void**)&h_commit_) &&
              mapped(mapped_blocks_, T * N * 4, (void**)&h_ple_, (void**)&h_ple_) &&
              mapped(mapped_blocks_, T * 4 + 16, (void**)&h_out_, (void**)&h_out_) &&
              mapped(mapped_blocks_, T * N * 4, (void**)&h_x_, (void**)&h_x_) &&
              mapped(mapped_blocks_, T * K * 4, (void**)&h_ids_, (void**)&h_ids_) &&
              mapped(mapped_blocks_, T * K * 4, (void**)&h_w_, (void**)&h_w_) &&
              mapped(mapped_blocks_, T * K * N * 4, (void**)&h_ymiss_, (void**)&h_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the plan block, one per group: counts | start | dst | tok | pad | ptr | ptr2 | start2
    cap_ = (int64_t)(T * K);
    plan_i32_ = plan_i32(cap_);
    if (!mapped(mapped_blocks_, (size_t)plan_i32_ * 4 * 2 + 64, (void**)&h_plan_, (void**)&h_plan_)) {
        err = "verify: mapped plan allocation failed";
        return false;
    }
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * 4);
        pos_ = b.take<int32_t>(T * NH); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N); x_ = b.take<float>(T * N);
        w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        plan_ = b.take<int32_t>(2 * ((uint64_t)plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t)kStagingBlobs * (uint64_t)hits.blob);
        hist_snap_ = b.take<float>(T * HS);
    };
    Bump count;
    carve(count);
    arena_.assign((size_t)count.used, 0);
    Bump real;
    real.base = arena_.data();
    carve(real);
    sink_.cap = cap_;
    sink_.publish = &Verifier::publish_plan;
    sink_.fetch = &Verifier::fetch_dma;
    sink_.ctx = this;
    set_plan_slot(0);
    cs_.reset(new HostStream());
    copy_.reset(new HostStream());
    VDBG("window up to %d tokens, %.1f MiB of device buffers\n", max_t, (double)count.used / 1048576.0);
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t)t * (size_t)(g_->hc * g_->n_embd); }

bool Verifier::record_window(int T, HostGraph& out, std::string& err) {
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const VerifyTables& wt = *wt_;
    const int G = (split_ && T >= 2) ? 2 : 1;
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    groups_[T] = G;
    order_[T].clear();
    const uint64_t N = g.n_embd, HC = g.hc, K = (uint64_t)ss.k, NH = g.n_head, HS = (uint64_t)kPleHist * g.hc_dim();
    const int64_t blob = hits_.blob;
    // the layers' weights must be present and native: the window reproduces the native decode path
    for (int64_t l = 0; l < g.n_layers; ++l) {
        static const char* gdn_w[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"};
        static const char* qsa_w[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"};
        const bool qsa = g.is_qsa_layer((int)l);
        for (int i = 0; i < (qsa ? 4 : 3); ++i) {
            const char* nm = qsa ? qsa_w[i] : gdn_w[i];
            const WeightRef* w = need(wt, l, nm, err);
            if (w == nullptr || !native_of(w, "blk." + std::to_string(l) + "." + nm, err)) return false;
        }
    }
    auto& nodes = out.nodes;
    nodes.clear();
    // the window's per-token inputs, copied FROM the mapped staging `run` fills before every launch
    nodes.push_back([this, T, NH, N] {
        std::memcpy(tok_, h_tok_, (size_t)T * 4);
        std::memcpy(step_, h_step_, (size_t)T * 16);
        std::memcpy(pos_, h_pos_, (size_t)T * NH * 4);
        std::memcpy(ple_, h_ple_, (size_t)T * N * 4);
    });
    const bool ple_ready = ss.ple.state != PleRun::Idle && (bool)wt.ple;
    auto ctx_of = [=](int64_t l, int grp) {
        WindowCtx c;
        c.layer = l; c.group = grp; c.tb = tb_[grp]; c.te = te_[grp]; c.T = T;
        c.pos0 = last_pos0_; c.tokens = tok_; c.R = R_; c.x = x_; c.ids = ids_; c.w = w_;
        c.parts = parts_; c.hit_out = hit_out_; c.eps = EPS;
        return c;
    };
    // pre(l, group): up to the ring.  The PLE layer snapshots the history after every token's step.
    auto pre = [&](int64_t l, int grp) {
        const WindowCtx c = ctx_of(l, grp);
        const int tb = c.tb, n = c.te - c.tb;
        if (ple_ready && ple_applies(true, (int)l, 0)) {
            float* hist = ss.ple_hist;
            float* snap = hist_snap_;
            nodes.push_back([&wt, c, hist, snap, HS] {
                for (int t = c.tb; t < c.te; ++t) {
                    wt.ple(c, t);
                    std::memcpy(snap + (size_t)t * HS, hist, (size_t)HS * 4);
                }
            });
        }
        nodes.push_back([&wt, c] { wt.pre(c); });
        // doorbell_publish: this group's rows to the mapped payload, then the ring l*G + g + 1
        const uint32_t ring = (uint32_t)(l * G + grp + 1);
        nodes.push_back([this, tb, n, N, K, ring] {
            std::memcpy(h_x_ + (size_t)tb * N, x_ + (size_t)tb * N, (size_t)n * N * 4);
            std::memcpy(h_ids_ + (size_t)tb * K, ids_ + (size_t)tb * K, (size_t)n * K * 4);
            std::memcpy(h_w_ + (size_t)tb * K, w_ + (size_t)tb * K, (size_t)n * K * 4);
            seq_.store(ring, std::memory_order_release);
        });
        order_[T].push_back("pre(" + std::to_string(l) + "," + (grp ? "B" : "A") + ")");
    };
    // post(l, group): the planned experts, the PCIe share, the CPU's share, then the combine
    auto post = [&](int64_t l, int grp) {
        WindowCtx c = ctx_of(l, grp);
        const int tb = c.tb, n = c.te - c.tb;
        const uint32_t ring = (uint32_t)(l * G + grp + 1);
        const int64_t capx = cap_;
        int32_t* pl = plan_ + (size_t)grp * (size_t)(plan_i32_ + 16);
        const int64_t poff = plan_ptr_off(capx);
        c.dst = pl + 4 + (capx + 1);
        c.tok = c.dst + capx;
        nodes.push_back([this, grp, pl, ring] {
            wait_flag_ge(&flagA_, ring);                               // the pool published this group's plan
            std::memcpy(pl, h_plan_ + (size_t)grp * (size_t)plan_i32_, (size_t)plan_i32_ * 4);
        });
        nodes.push_back([&wt, c, pl, poff] {                           // the VRAM-resident share
            const unsigned long long* p = (const unsigned long long*)(pl + poff);
            for (int32_t i = 0; i < pl[0]; ++i) wt.hit(c, i, (const uint8_t*)(uintptr_t)p[i]);
        });
        const int mode = sink_.pcie_mode;
        nodes.push_back([this, &wt, c, pl, poff, capx, ring, grp, G, blob, mode] {
            wait_flag_ge(&flagB_, ring);                               // the PCIe share is staged or mapped
            unsigned long long* p2 = (unsigned long long*)(pl + poff) + capx;
            if (mode == 2) {
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t)(grp * per) * (size_t)blob;
                for (int32_t i = 0; i < pl[2] && i < per; ++i) {
                    std::memcpy(stage + (size_t)i * blob, (const void*)(uintptr_t)p2[i], (size_t)blob);
                    p2[i] = (unsigned long long)(uintptr_t)(stage + (size_t)i * blob);
                }
            }
            for (int32_t i = 0; i < pl[2]; ++i) wt.hit(c, pl[0] + i, (const uint8_t*)(uintptr_t)p2[i]);
        });
        nodes.push_back([this, c, pl, tb, n, N, K, ring] {
            wait_flag_ge(&flag_, ring);                                // the CPU's share is in the mapped rows
            std::memcpy(parts_ + (size_t)tb * K * N, h_ymiss_ + (size_t)tb * K * N, (size_t)n * K * N * 4);
            for (int32_t i = 0; i < pl[1]; ++i) {                      // moe_hit_add
                const size_t d = (size_t)c.dst[i];
                for (uint64_t e = 0; e < N; ++e) parts_[d * N + e] += hit_out_[d * N + e];
            }
        });
        nodes.push_back([&wt, c] { wt.post(c); });
        order_[T].push_back("post(" + std::to_string(l) + "," + (grp ? "B" : "A") + ")");
    };
    // pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | ...: B's mixer of layer l follows A's, and each
    // post follows its own pre
    for (int grp = 0; grp < G; ++grp) pre(0, grp);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int grp = 0; grp < G; ++grp) {
            post(l, grp);
            if (l + 1 < g.n_layers) pre(l + 1, grp);
        }
    nodes.push_back([this, &wt, T, HC, N] {
        for (int t = 0; t < T; ++t) h_out_[t] = wt.head(R_ + (size_t)t * HC * N, t);
    });
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (captured_[T]) return true;
    if (!record_window(T, exec_[T], err)) return false;
    captured_[T] = true;
    VDBG("captured the %d-token window (%zu nodes)\n", T, exec_[T].nodes.size());
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_captured_) return true;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const VerifyTables& wt = *wt_;
    const int MT = max_t_;
    const uint64_t HS = (uint64_t)kPleHist * g.hc_dim();
    auto& nodes = commit_exec_.nodes;
    nodes.clear();
    nodes.push_back([this, MT] { std::memcpy(commit_, h_commit_, (size_t)(2 + MT) * 4); });
    int64_t qsa_index = 0, gdn_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        CommitCtx c;
        c.layer = l;
        c.commit = commit_;
        c.max_t = MT;
        c.eps = EPS;
        if (!g.is_qsa_layer((int)l)) {
            c.gdn_index = gdn_index;
            c.gdn_state = ss.gdn_state + (size_t)gdn_index * gdn_state_floats(g);
            ++gdn_index;
        } else {
            if ((size_t)qsa_index >= ss.qsa_states.size()) { err = "verify commit: fewer QSA states than QSA layers"; return false; }
            c.qsa_index = qsa_index;
            c.qsa = &ss.qsa_states[(size_t)qsa_index];
            ++qsa_index;
        }
        nodes.push_back([&wt, c] { wt.commit(c); });
    }
    // the PLE history of the last kept token: snapshot commit[1] = n_keep - 1
    if (ss.ple.state != PleRun::Idle && wt.ple) {
        float* hist = ss.ple_hist;
        nodes.push_back([this, hist, HS] { std::memcpy(hist, hist_snap_ + (size_t)commit_[1] * HS, (size_t)HS * 4); });
    }
    commit_captured_ = true;
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.max_cells) { err = "verify: the window runs past the context"; return false; }
    last_pos0_ = pos0;
    if (!capture(T, err) || !capture_commit(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const qsa_cs::QsaShapes s = shapes_of(g);
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        const auto st = qsa_cs::step_fill_host((int)(pos0 + t), s.top_k, s.idx_block);
        h_step_[t * 4 + 0] = st.pos; h_step_[t * 4 + 1] = st.n_kv; h_step_[t * 4 + 2] = st.n_bid; h_step_[t * 4 + 3] = st.width;
        for (uint64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t)(pos0 + t);
    }
    seq_.store(0); flag_.store(0); flagA_.store(0); flagB_.store(0);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    graph_launch(&exec_[T], *cs_);
    auto fail = [&](const std::string& why) {
        err = why;
        const uint32_t all = 0x7fffffffu;                              // release every wait of the window
        flag_.store(all); flagA_.store(all); flagB_.store(all);
        cs_->synchronize();
        copy_->synchronize();
        return false;
    };
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    for (int64_t k = 0; k < (int64_t)g.n_layers * G; ++k) {
        const int64_t l = k / G;
        const int grp = (int)(k % G);
        const uint32_t want = (uint32_t)(k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        while (seq_.load(std::memory_order_acquire) < want) {
            __builtin_ia32_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                if (cs_->idle() && seq_.load() < want)
                    return fail("verify: layer " + std::to_string(l) + " never rang (graph finished)");
            }
            if (now - a > std::chrono::seconds(20)) return fail("verify: timed out at layer " + std::to_string(l));
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        cur_grp_ = grp;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        if (pool != nullptr)
            pool(user, h_x_ + (size_t)payload_floats(tb, g.n_embd), h_ids_ + (size_t)tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t)pool_rows(tb, ss.k) * g.n_embd, l);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (flagA_.load() != want) {                                   // the pool published no plan: an empty one
            sink_.counts[0] = 0; sink_.counts[1] = 0; sink_.counts[2] = 0;
            sink_.start[0] = 0; sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            flagA_.store(want, std::memory_order_release);
            raise_flag(&flagB_, want);
        }
        flag_sets_[flag_index(0, l, grp)] = (uint32_t)windows + 1;   // this window's plan for (l, grp) is out
        flag_sets_[flag_index(1, l, grp)] = (uint32_t)windows + 1;   // and its PCIe share is staged or mapped
        flag_.store(want, std::memory_order_release);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    cs_->synchronize();
    copy_->synchronize();                                              // no copy of this window raises flag B later
    for (int t = 0; t < T; ++t) out[t] = h_out_[t];
    ++windows;
    return true;
}

// The pool's plan for a group goes to that group's slot; in a split window each group owns half the staging blobs.
void Verifier::set_plan_slot(int grp) {
    const int64_t cap = cap_;
    int32_t* base = h_plan_ + (size_t)grp * (size_t)plan_i32_;
    const int64_t poff = plan_ptr_off(cap);
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*)(base + poff);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + poff + 4 * cap;
    const int G = groups_[last_t_] > 0 ? groups_[last_t_] : 1;
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long)(uintptr_t)(staging_ + (size_t)(grp * per) * (size_t)hits_.blob);
    sink_.staging_cap = per;
}

// Flag B only rises: the copy engine's host functions may finish out of order and must leave the maximum.
void Verifier::raise_flag(std::atomic<uint32_t>* flag, uint32_t value) {
    uint32_t cur = flag->load(std::memory_order_seq_cst);
    while (cur < value && !flag->compare_exchange_weak(cur, value, std::memory_order_seq_cst)) {}
}

// The PCIe share of the misses: copied into this group's staging on the copy stream, flag B raised when they landed.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*)ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(&v->flagB_, want); return; }
    uint8_t* stage = (uint8_t*)(uintptr_t)v->sink_.staging;
    for (int i = 0; i < n; ++i) {
        const uint8_t* s = src[i];
        uint8_t* d = stage + (size_t)i * bytes;
        v->copy_->enqueue([d, s, bytes] { std::memcpy(d, s, bytes); });
    }
    std::atomic<uint32_t>* fb = &v->flagB_;
    v->copy_->enqueue([fb, want] { raise_flag(fb, want); });
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*)ctx;
    std::atomic_thread_fence(std::memory_order_release);
    v->flagA_.store(v->cur_layer_ + 1, std::memory_order_release);
}

// [n_keep, n_keep - 1, pos0 + t for t < n_keep else -1]; afterwards the PLE n-gram window holds the last two kept tokens.
bool Verifier::commit(int n_keep, std::string& err) {
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t)(last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    graph_launch(&commit_exec_, *cs_);
    cs_->synchronize();
    for (int t = 0; t < n_keep; ++t) {
        ss_->ple_prev[0] = ss_->ple_prev[1];
        ss_->ple_prev[1] = last_tokens_[t];
    }
    last_keep_ = n_keep;
    ms_commit += ms_since(t0);
    return true;
}

int accept_greedy(const int32_t* window, const int32_t* out, int T) {
    if (T < 1) return 0;
    int n_keep = 1;
    while (n_keep < T && window[n_keep] == out[n_keep - 1]) ++n_keep;
    return n_keep;
}

int64_t window_union_misses(const int32_t* ids, int T, int64_t k, const int32_t* res_layer, int64_t n_expert) {
    std::vector<uint8_t> seen((size_t)std::max<int64_t>(n_expert, 0), 0);
    int64_t n = 0;
    for (int64_t i = 0; i < (int64_t)T * k; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert || res_layer[e] >= 0 || seen[(size_t)e]) continue;
        seen[(size_t)e] = 1;
        ++n;
    }
    return n;
}

}  // namespace spec_window
}  // namespace core
}  // namespace baloon
