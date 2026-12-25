// src/core/session.cpp - one token through all layers (port of the reference src/core/session.cpp).
// The session arena carve, per-layer GDN state slices, per-token QSA staging, the per-layer pre/post capture split at
// the router, the doorbell-driven host loop that runs the CPU expert pool between pre[l] and post[l], the single
// whole-token graph, and the stage-prefix timing derivations.  Streams, events and graphs are HostStream/HostEvent/
// HostGraph (core_session.hpp); the layer itself is block_layer_pre/post with the hooks a SessionTables hands back.
#include "baloon/core_session_state.hpp"
#include "baloon/qsa_cache_step.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

// The doorbell spin's pause.  Guarded because it is x86-only; elsewhere the spin is just less polite.
#if defined(__x86_64__) || defined(__i386__)
#define REF_SPIN_PAUSE() __builtin_ia32_pause()
#else
#define REF_SPIN_PAUSE() ((void)0)
#endif

namespace baloon {
namespace core {

// ---- host stream -------------------------------------------------------------------------------------------------------
HostStream::HostStream() : worker_([this] { run(); }) {}
HostStream::~HostStream() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
}
void HostStream::enqueue(std::function<void()> f) {
    {
        std::lock_guard<std::mutex> lk(m_);
        q_.push_back(std::move(f));
        ++enq_;
    }
    cv_.notify_one();
}
void HostStream::run() {
    for (;;) {
        std::function<void()> f;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [this] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;
            f = std::move(q_.front());
            q_.pop_front();
        }
        f();
        {
            std::lock_guard<std::mutex> lk(m_);
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
        idle_cv_.notify_all();
    }
}
void HostStream::synchronize() {
    std::unique_lock<std::mutex> lk(m_);
    idle_cv_.wait(lk, [this] { return done_.load(std::memory_order_acquire) >= enq_; });
}

static int64_t steady_ns() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(C::now().time_since_epoch()).count();
}
void event_record(HostEvent& e, HostStream& st) {
    e.at_ns = std::make_shared<std::atomic<int64_t>>(-1);
    auto at = e.at_ns;
    st.enqueue([at] { at->store(steady_ns(), std::memory_order_release); });
    e.ticket = st.submitted();
}
bool event_query(const HostEvent& e, const HostStream& st) { return st.reached(e.ticket); }
double event_elapsed_ms(const HostEvent& a, const HostEvent& b) {
    const int64_t ta = a.at_ns->load(std::memory_order_acquire), tb = b.at_ns->load(std::memory_order_acquire);
    if (ta < 0 || tb < 0) return 0.0;
    return (double)(tb - ta) / 1e6;
}
bool graph_launch(const HostGraph* g, HostStream& st) {
    if (g == nullptr || g->nodes.empty()) return false;
    for (const auto& n : g->nodes) st.enqueue(n);     // node by node: a ring mid-graph is visible mid-graph
    return true;
}

// ---- arena -------------------------------------------------------------------------------------------------------------
// The floats one GDN layer's recurrent + conv state needs.  A session with 36 GDN layers gives each its own: they
// cannot share, because the recurrence is the whole point.
uint64_t gdn_state_floats(const ModelGeometry& g) {
    return g.gdn_s * g.gdn_v_heads * g.gdn_s + g.conv_channels() * (g.d_conv - 1);
}

// NG_HIST rows of hc_dim floats: the PLE conv's history, the ONLY PLE state that lives in the session arena.
uint64_t ple_hist_bytes(const ModelGeometry& g) { return (uint64_t)kPleHist * g.hc_dim() * sizeof(float); }

static uint64_t qsa_rope_bytes(int64_t max_cells) { return (uint64_t)max_cells * (kQsaNRot / 2) * 4 * 2; }
static uint64_t qsa_cache_bytes(const ModelGeometry& g, int64_t max_cells) {
    return qsa_state_bytes(QsaStateDims{(uint64_t)max_cells, g.n_head_kv, g.head_dim, 64});
}
// One QSA layer's state: cache + indexer, the RoPE cos/sin tables when it is the one that carries them, the per-token
// step counts (+16 for the aligned attention status) and pos_dev.
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope) {
    uint64_t n = align_up16(qsa_cache_bytes(g, max_cells));
    if (with_rope) n += qsa_rope_bytes(max_cells);
    n += 4 * sizeof(int32_t) + 16;
    n += g.n_head * 4;
    return align_up16(n) + 256;
}

static GdnDims gdn_dims(const ModelGeometry& g) { return GdnDims{1, g.conv_channels(), g.value_dim(), g.gdn_v_heads, g.value_dim()}; }
static QsaDims qsa_dims(const ModelGeometry& g, int64_t max_cells) { return QsaDims{1, g.n_head, g.head_dim, g.n_head_kv, (uint64_t)max_cells}; }
static MoeDims moe_dims(const ModelGeometry& g, int64_t k) { return MoeDims{1, g.n_embd, g.n_expert, (uint64_t)k}; }
static BlockDims block_dims(const ModelGeometry& g) { return BlockDims{1, g.n_embd, g.hc, g.n_head, g.head_dim, g.n_head_kv}; }

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k) {
    uint64_t n = 0;
    n += gdn_buffers_bytes(gdn_dims(g));
    n += (uint64_t)g.n_gdn_layers() * gdn_state_floats(g) * 4;
    // One QSA state carries the RoPE table; the others borrow it.
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, true) + (uint64_t)(g.n_qsa_layers() - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(qsa_dims(g, max_cells));
    n += moe_buffers_bytes(moe_dims(g, k));
    n += block_buffers_bytes(block_dims(g));
    n += ple_hist_bytes(g);
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

// Carve one QSA state at `p`: cache regions, then (state 0 only) the RoPE tables, then step and pos_dev.
static void qsa_carve(const ModelGeometry& g, int64_t max_cells, uint8_t* p, uint64_t bytes, QsaState& st, QsaStage& sg,
                      const QsaStage* share_rope) {
    const uint64_t cache = qsa_cache_bytes(g, max_cells);
    qsa_state_init(st, p, cache, QsaStateDims{(uint64_t)max_cells, g.n_head_kv, g.head_dim, 64});
    uint64_t used = align_up16(cache);
    if (share_rope != nullptr) {
        sg.cos_tab = share_rope->cos_tab;
        sg.sin_tab = share_rope->sin_tab;
    } else {
        const uint64_t tab = (uint64_t)max_cells * (kQsaNRot / 2) * 4;
        sg.cos_tab = (float*)(p + used); used += tab;
        sg.sin_tab = (float*)(p + used); used += tab;
    }
    sg.step_dev = (int32_t*)(p + used); used += 4 * sizeof(int32_t) + 16;
    sg.pos_dev = (int32_t*)(p + used); used += g.n_head * 4;
    (void)bytes;
    sg.host_pos.assign((size_t)g.n_head, 0);
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s) {
    uint8_t* p = (uint8_t*)base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };
    s.max_cells = max_cells;
    s.k = k;
    const uint64_t gb = gdn_buffers_bytes(gdn_dims(g));
    gdn_buffers_init(s.gdn, take(gb), gb, gdn_dims(g));
    s.gdn_state = (float*)take((uint64_t)g.n_gdn_layers() * gdn_state_floats(g) * 4);

    // the QSA states are separate carves from one arena: state 0 holds the RoPE table, the rest borrow it
    const int64_t nq = g.n_qsa_layers();
    const uint64_t first = qsa_state_bytes(g, max_cells, true), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(nq > 0 ? first + (uint64_t)(nq - 1) * rest : 0);
    s.qsa_states.assign((size_t)nq, QsaState{});
    s.qsa_stage.assign((size_t)nq, QsaStage{});
    const uint64_t qb = qsa_buffers_bytes(qsa_dims(g, max_cells));
    s.qsa_buf_arena = take(qb);
    for (int64_t i = 0; i < nq; ++i)
        qsa_carve(g, max_cells, s.qsa_state_arena + (i == 0 ? 0 : first + (uint64_t)(i - 1) * rest), i == 0 ? first : rest,
                  s.qsa_states[(size_t)i], s.qsa_stage[(size_t)i], i == 0 ? nullptr : &s.qsa_stage[0]);
    qsa_buffers_init(s.qsa_bufs, s.qsa_buf_arena, qb, qsa_dims(g, max_cells));

    const uint64_t mb = moe_buffers_bytes(moe_dims(g, k));
    s.moe_arena = take(mb);
    moe_buffers_init(s.moe, s.moe_arena, mb, moe_dims(g, k));
    const uint64_t bb = block_buffers_bytes(block_dims(g));
    s.block_arena = take(bb);
    block_buffers_init(s.block, s.block_arena, bb, block_dims(g));
    // THE PLE HISTORY: sequence state, carved here and zeroed by session_zero; it survives every token.
    s.ple_hist = (float*)take(ple_hist_bytes(g));
    s.R = (float*)s.block.at(1);
    return used;
}

// Selects the GDN state slice of `layer`: the count of earlier non-QSA layers.  Shared by the direct and captured
// paths so the two cannot disagree about which slice a layer owns.  The conv state follows the recurrent state.
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (g.is_qsa_layer((int)layer)) return;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < layer; ++l)
        if (!g.is_qsa_layer((int)l)) ++gdn_index;
    s.gdn_cur_state = s.gdn_state + (size_t)gdn_index * gdn_state_floats(g);
    s.gdn_cur_conv = s.gdn_cur_state + g.gdn_s * g.gdn_v_heads * g.gdn_s;
}

// The per-token staging every QSA layer's captured H2D reads FROM.  Must run before each replay: the graphs captured
// the SOURCE POINTER, not the value.  Every head gets pos_base + pos.
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
        QsaStage& q = s.qsa_stage[(size_t)i];
        const auto st = qsa_cs::step_fill_host((int)pos);
        q.host_step[0] = st.pos;
        q.host_step[1] = st.n_kv;
        q.host_step[2] = st.n_bid;
        q.host_step[3] = st.width;
        for (int64_t h = 0; h < (int64_t)g.n_head; ++h) q.host_pos[(size_t)h] = (int32_t)(pos_base + pos);
    }
}

// ---- reset -------------------------------------------------------------------------------------------------------------
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, HostStream& stream) {
    float* R = s.R;
    const uint64_t n_embd = g.n_embd, hc = g.hc;
    // the residual: `hc` copies of the one vector a caller hands in (a sequence's first token is the embedding
    // broadcast to every stream), or zeros
    if (R_init != nullptr) {
        for (uint64_t c = 0; c < hc; ++c)
            stream.enqueue([R, R_init, c, n_embd] { std::memcpy(R + c * n_embd, R_init, (size_t)n_embd * 4); });
    } else {
        stream.enqueue([R, hc, n_embd] { std::memset(R, 0, (size_t)(hc * n_embd) * 4); });
    }
    // every GDN layer's recurrence and conv history
    float* gs = s.gdn_state;
    const uint64_t gbytes = (uint64_t)g.n_gdn_layers() * gdn_state_floats(g) * 4;
    stream.enqueue([gs, gbytes] { std::memset(gs, 0, (size_t)gbytes); });
    // every QSA layer's cache and indexer
    for (auto& q : s.qsa_states) {
        QsaState* qp = &q;
        stream.enqueue([qp] { qsa_state_zero(*qp); });
    }
    // AND THE PLE'S CONV HISTORY AND TOKEN WINDOW: a warm history would convolve over another sequence's rows, and
    // a missing predecessor is the EOS cut, which is what a sequence boundary is.
    float* ph = s.ple_hist;
    const uint64_t pbytes = ple_hist_bytes(g);
    stream.enqueue([ph, pbytes] { std::memset(ph, 0, (size_t)pbytes); });
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

// ---- one layer's captured work -----------------------------------------------------------------------------------------
static SessionLayerCtx layer_ctx(const ModelGeometry& g, int64_t l, int64_t qsa_index, SessionState& s) {
    gdn_point_at(g, l, s);
    const bool qsa = g.is_qsa_layer((int)l);
    SessionLayerCtx c;
    c.layer = (int)l;
    c.gdn_state = qsa ? nullptr : s.gdn_cur_state;
    c.gdn_conv_state = qsa ? nullptr : s.gdn_cur_conv;
    if (!s.qsa_states.empty()) {
        const size_t qi = qsa ? (size_t)qsa_index : 0;
        c.qsa = &s.qsa_states[qi];
        c.stage = &s.qsa_stage[qi];
    }
    return c;
}
static BlockCall block_call(const ModelGeometry& g, const SessionState& s, int64_t l, int stage_prefix, int half) {
    BlockCall bc;
    bc.layer = (int)l;
    bc.n_layers = g.n_layers;
    bc.stage_prefix = stage_prefix;
    bc.half = half;
    bc.ple_ready = s.ple.state != PleRun::Idle;
    bc.max_cells = s.max_cells;
    return bc;
}
// The QSA layer's captured H2D: the step counts and positions copied FROM the pinned staging stage_token fills.
static void push_qsa_upload(std::vector<std::function<void()>>& nodes, const SessionLayerCtx& c, uint64_t n_head) {
    QsaStage* st = c.stage;
    nodes.push_back([st, n_head] {
        std::memcpy(st->step_dev, st->host_step, sizeof(st->host_step));
        std::memcpy(st->pos_dev, st->host_pos.data(), (size_t)n_head * 4);
    });
}
// pre: [QSA upload] block_layer_pre, and the doorbell rung when the router (stage 4) ran: ring value l + 1.
static bool build_pre(const SessionTables& tables, const ModelGeometry& g, SessionState& s, int64_t l,
                      const SessionLayerCtx& base, int stage_prefix, int half, HostGraph& out) {
    SessionLayerCtx c = base;
    c.stage_prefix = stage_prefix;
    c.half = half;
    out.nodes.clear();
    if (g.is_qsa_layer((int)l) && c.stage) push_qsa_upload(out.nodes, c, g.n_head);
    const BlockHooks hooks = tables.pre(c);
    const BlockCall bc = block_call(g, s, l, stage_prefix, half);
    out.nodes.push_back([bc, hooks] { block_layer_pre(bc, hooks); });
    if (stage_runs(stage_prefix, half, 4)) {
        Doorbell* db = s.db;
        const uint64_t ring = (uint64_t)l + 1;
        out.nodes.push_back([db, ring] { doorbell_raise(db, ring); });
    }
    return true;
}
// post: combine the pool's answer (`parts`, baked) with THIS layer's weights and write the residual back.
static bool build_post(const SessionTables& tables, const ModelGeometry& g, SessionState& s, int64_t l,
                       const SessionLayerCtx& base, const float* parts, HostGraph& out) {
    SessionLayerCtx c = base;
    c.parts = parts;
    const BlockHooks hooks = tables.post(c);
    const BlockCall bc = block_call(g, s, l, 0, 0);
    BlockResult pre;
    pre.fused = layer_fused_gr(0, 0, bc.gr_supported);
    out.nodes.clear();
    out.nodes.push_back([bc, hooks, pre] { block_layer_post(bc, hooks, pre); });
    return true;
}

// ---- direct path -------------------------------------------------------------------------------------------------------
bool session_token(const SessionTables& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                   const float* parts, HostStream& stream, bool sync_every_layer, std::string& err) {
    if (!tables.pre || !tables.post) { err = "session_token: no layer tables"; return false; }
    stage_token(g, pos, pos_base, s);
    int64_t qsa_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const SessionLayerCtx c = layer_ctx(g, l, qsa_index, s);
        HostGraph pre, post;
        build_pre(tables, g, s, l, c, 0, 0, pre);
        build_post(tables, g, s, l, c, parts, post);
        // the direct path runs the layer without the doorbell: drop the ring node
        if (stage_runs(0, 0, 4)) pre.nodes.pop_back();
        graph_launch(&pre, stream);
        graph_launch(&post, stream);
        if (g.is_qsa_layer((int)l)) ++qsa_index;
        if (sync_every_layer) stream.synchronize();
    }
    return true;
}

// ---- capture -----------------------------------------------------------------------------------------------------------
bool session_capture(const SessionTables& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split) {
    if (gr.layers_captured) return true;
    if (!tables.pre || !tables.post) { err = "session_capture: no layer tables"; return false; }
    const size_t n = (size_t)g.n_layers;
    gr.execs.assign(n, HostGraph{});
    gr.posts.assign(n, HostGraph{});
    if (split) {
        gr.preA.assign(n, HostGraph{});
        gr.preB.assign(n, HostGraph{});
        for (auto& p : gr.preP) p.assign(n, HostGraph{});
    }
    gr.split_captured = split;
    gr.n = 0;
    int64_t qsa_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        // TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER: `pre` ends with the doorbell rung; the host then runs the CPU
        // pool on what it published; `post` combines those experts with THIS layer's weights.
        const SessionLayerCtx c = layer_ctx(g, l, qsa_index, s);
        if (!build_pre(tables, g, s, l, c, 0, 0, gr.execs[(size_t)l])) {
            err = "session_capture: pre layer " + std::to_string(l);
            return false;
        }
        build_post(tables, g, s, l, c, parts, gr.posts[(size_t)l]);
        if (split) {
            build_pre(tables, g, s, l, c, 0, 1, gr.preA[(size_t)l]);
            build_pre(tables, g, s, l, c, 0, 2, gr.preB[(size_t)l]);
            // prefixes 1..5, all through the stage-prefix parameter, including the fifth
            for (int k = 1; k <= kSessionPrefixes; ++k) build_pre(tables, g, s, l, c, k, 0, gr.preP[k - 1][(size_t)l]);
        }
        ++gr.n;
        if (g.is_qsa_layer((int)l)) ++qsa_index;
    }
    gr.layers_captured = true;
    gr.parts_dev = const_cast<float*>(parts);   // the address the graphs baked in; the loop copies here
    return true;
}

bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    HostStream& stream, std::string& err) {
    if (!gr.layers_captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    stage_token(g, pos, pos_base, s);
    gr.launches = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {   // only the pre graphs: n_layers launches
        if (!graph_launch(&gr.execs[(size_t)l], stream)) { err = "session_replay: layer " + std::to_string(l); return false; }
        ++gr.launches;
    }
    return true;
}

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                         HostStream& stream, std::string& err) {
    if (!gr.layers_captured || gr.n != g.n_layers || gr.posts.size() != (size_t)g.n_layers) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    stage_token(g, pos, pos_base, s);
    gr.launches = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        // pre[l] then post[l] on one stream: post reads what pre wrote (2 * n_layers launches, the true floor)
        if (!graph_launch(&gr.execs[(size_t)l], stream)) { err = "session_replay_full: pre[" + std::to_string(l) + "]"; return false; }
        if (!graph_launch(&gr.posts[(size_t)l], stream)) { err = "session_replay_full: post[" + std::to_string(l) + "]"; return false; }
        gr.launches += 2;
    }
    return true;
}

void session_graphs_free(SessionGraphs& gr) {
    gr.execs.clear();
    gr.posts.clear();
    gr.preA.clear();
    gr.preB.clear();
    for (auto& p : gr.preP) p.clear();
    gr.split_captured = false;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.layers_captured = false;
}

// ---- the doorbell loop -------------------------------------------------------------------------------------------------
static std::atomic<int64_t> g_loop_allocs{0};
int64_t session_loop_allocs() { return g_loop_allocs.load(std::memory_order_relaxed); }

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    if (parts_bytes_in == 0 || parts_bytes_in % sizeof(float) != 0) {
        err = "SessionLoopScratch::init: parts_bytes must be a positive multiple of 4";
        return false;
    }
    parts_bytes = parts_bytes_in;
    parts.assign(parts_bytes / sizeof(float), 0.0f);   // the pool's staging, zeroed: the first copy sends zeros
    g_loop_allocs.fetch_add(1, std::memory_order_relaxed);
    y_miss = parts.data();
    probe = HostEvent{};
    return true;
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  SessionPoolFn pool, SessionHitFn hits, void* user, bool overlap, HostStream& stream, std::string& err,
                  float* dump_layers, SessionLoopScratch* scratch) {
    if (!gr.layers_captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr || s.db->word == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }

    const int64_t k = s.k;
    const size_t parts_bytes = (size_t)k * g.n_embd * 4;
    ++gr.calls_total;
    stage_token(g, pos, pos_base, s);

    SessionLoopScratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }
    float* y_miss = scratch->y_miss;
    HostEvent& probe = scratch->probe;
    float* parts_dev = gr.parts_dev;
    auto copy_parts = [&] { stream.enqueue([parts_dev, y_miss, parts_bytes] { std::memcpy(parts_dev, y_miss, parts_bytes); }); };
    const size_t r_floats = (size_t)g.hc * g.n_embd;
    auto dump = [&](int64_t row) {
        if (dump_layers == nullptr) return;
        float* dst = dump_layers + (size_t)row * r_floats;
        const float* R = s.R;
        stream.enqueue([dst, R, r_floats] { std::memcpy(dst, R, r_floats * sizeof(float)); });
    };

    copy_parts();                       // zeros to `parts` before the first layer
    doorbell_reset(s.db);
    uint64_t expected = 0;
    dump(0);                            // the input residual
    gr.launches = 0;
    if (!graph_launch(&gr.execs[0], stream)) { err = "session_loop: launch pre[0]"; return false; }
    ++gr.launches;
    event_record(probe, stream);

    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto t_launch = Clock::now();
        const uint64_t want = ++expected;
        bool rang = false, mid_graph = false;
        for (;;) {
            const bool ended = event_query(probe, stream);
            if (!rang && doorbell_value(s.db) >= want) {
                rang = true;
                mid_graph = !ended;
            }
            if (ended) break;           // the graph has ended
            if (rang) break;            // rung, and the graph is still running: the overlap
            REF_SPIN_PAUSE();
        }
        if (mid_graph) ++gr.rings_mid_graph;
        const auto t_ring = Clock::now();
        gr.ms_to_ring += std::chrono::duration<double, std::milli>(t_ring - t_launch).count();
        // the sequence is monotonic, so a graph that ended without reaching `want` never rang: an error, not a race
        if (!rang) {
            err = "session_loop: layer " + std::to_string(l) + " ended without ringing";
            stream.synchronize();
            return false;
        }
        if (hits != nullptr) hits(user, stream, LoopHitPhase::Launch, s.db->ids, k);
        if (pool != nullptr) pool(user, s.db->x_f, s.db->ids, s.db->weights, (int64_t)g.n_embd, k, y_miss);
        copy_parts();                   // the pool's answer, before post[l] combines it with THIS layer's weights
        if (hits != nullptr) hits(user, stream, LoopHitPhase::Combine, nullptr, 0);
        if (!graph_launch(&gr.posts[(size_t)l], stream)) {
            err = "session_loop: launch post[" + std::to_string(l) + "]";
            stream.synchronize();
            return false;
        }
        ++gr.launches;
        dump(l + 1);
        if (!overlap) stream.synchronize();   // the comparison arm: one sync per layer
        if (l + 1 < g.n_layers) {
            if (!graph_launch(&gr.execs[(size_t)l + 1], stream)) {
                err = "session_loop: launch pre[" + std::to_string(l + 1) + "]";
                stream.synchronize();
                return false;
            }
            ++gr.launches;
            event_record(probe, stream);
        }
        gr.ms_host += std::chrono::duration<double, std::milli>(Clock::now() - t_ring).count();
    }
    stream.synchronize();
    return true;
}

// ---- stage prefixes ----------------------------------------------------------------------------------------------------
bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, HostStream& stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err) {
    if (!gr.split_captured || gr.preA.empty() || gr.preB.empty()) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    stage_token(g, pos, pos_base, s);
    // four events PER LAYER: reusing four would need a sync per layer, which reports the serialised time
    const int64_t n = g.n_layers;
    std::vector<HostEvent> ev((size_t)(n * 4));
    for (int64_t l = 0; l < n; ++l) {
        event_record(ev[(size_t)(l * 4 + 0)], stream);
        if (!graph_launch(&gr.preA[(size_t)l], stream)) { err = "stages: preA"; return false; }
        event_record(ev[(size_t)(l * 4 + 1)], stream);
        if (!graph_launch(&gr.preB[(size_t)l], stream)) { err = "stages: preB"; return false; }
        event_record(ev[(size_t)(l * 4 + 2)], stream);
        if (!graph_launch(&gr.posts[(size_t)l], stream)) { err = "stages: post"; return false; }
        event_record(ev[(size_t)(l * 4 + 3)], stream);
    }
    stream.synchronize();
    mixer_per_layer.assign((size_t)n, 0.0);
    ms_ffn = 0;
    ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        mixer_per_layer[(size_t)l] = event_elapsed_ms(ev[(size_t)(l * 4 + 0)], ev[(size_t)(l * 4 + 1)]);
        ms_ffn += event_elapsed_ms(ev[(size_t)(l * 4 + 1)], ev[(size_t)(l * 4 + 2)]);
        ms_post += event_elapsed_ms(ev[(size_t)(l * 4 + 2)], ev[(size_t)(l * 4 + 3)]);
    }
    return true;
}

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                           HostStream& stream, double& ms_mixer, double& ms_ffn, double& ms_post, std::string& err) {
    std::vector<double> per;
    if (!session_replay_stages_per_layer(g, pos, pos_base, s, gr, stream, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, HostStream& stream, int k, double& ms, std::string& err) {
    if (!gr.split_captured || gr.preP[0].empty()) { err = "session_replay_stage_sweep: not captured with the split"; return false; }
    if (k < 1 || k > kSessionPrefixes) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    stage_token(g, pos, pos_base, s);
    HostEvent a, b;
    event_record(a, stream);
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (!graph_launch(&gr.preP[k - 1][(size_t)l], stream)) { err = "session_replay_stage_sweep: launch"; return false; }
    event_record(b, stream);
    stream.synchronize();
    ms = event_elapsed_ms(a, b);
    return true;
}

bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, HostStream& stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err) {
    if (!gr.split_captured || gr.preP[0].empty()) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    stage_token(g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_bytes = (size_t)g.hc * g.n_embd * sizeof(float);
    std::vector<float> saved((size_t)g.hc * g.n_embd);
    float* sv = saved.data();
    float* R = s.R;
    std::vector<HostEvent> ev((size_t)(n * 6));
    mixer_per_layer.assign((size_t)n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        // each prefix starts from the saved residual, so prefix k and k+1 differ only in stage k
        stream.enqueue([sv, R, r_bytes] { std::memcpy(sv, R, r_bytes); });
        for (int k = 1; k <= kSessionPrefixes; ++k) {
            if (k > 1) stream.enqueue([sv, R, r_bytes] { std::memcpy(R, sv, r_bytes); });
            event_record(ev[(size_t)(l * 6 + k - 1)], stream);
            const HostGraph* ge = (k == kSessionPrefixes) ? &gr.execs[(size_t)l] : &gr.preP[k - 1][(size_t)l];
            if (!graph_launch(ge, stream)) {
                err = "session_replay_stage_prefixes: launch prefix " + std::to_string(k);
                stream.synchronize();
                return false;
            }
        }
        event_record(ev[(size_t)(l * 6 + 5)], stream);
    }
    stream.synchronize();
    double t[5] = {0, 0, 0, 0, 0};
    for (int64_t l = 0; l < n; ++l) {
        double p[5];
        for (int k = 0; k < 5; ++k) p[k] = event_elapsed_ms(ev[(size_t)(l * 6 + k)], ev[(size_t)(l * 6 + k + 1)]);
        for (int k = 0; k < 5; ++k) t[k] += p[k];
        mixer_per_layer[(size_t)l] = p[2];   // prefix 3 IS the mixer: stages 0..2
    }
    // stage k's time is prefix k minus prefix k-1; the five add back up to prefix 5
    stage_ms = {t[0], t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3]};
    return true;
}

// ---- the whole-token graph ---------------------------------------------------------------------------------------------
// The device side of the doorbell (reference doorbell_wait): the graph waits until the host's flag reaches `want`.
// A device would stall; the host model gives up after the run's own 20 s limit plus a margin so a failed run cannot
// wedge the stream's worker forever.
static void wait_flag(const Doorbell* db, uint64_t want) {
    const auto t0 = std::chrono::steady_clock::now();
    while (db->flag->load(std::memory_order_acquire) < want) {
        REF_SPIN_PAUSE();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(25)) return;
    }
}

bool session_capture_token(const SessionTables& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err) {
    if (tg.captured) return true;
    if (!tables.pre || !tables.post) { err = "session_capture_token: no layer tables"; return false; }
    if (s.db == nullptr || s.db->flag == nullptr || s.db->word == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes == 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    tg.exec.nodes.clear();
    int64_t qsa_index = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const SessionLayerCtx c = layer_ctx(g, l, qsa_index, s);
        HostGraph pre, post;
        build_pre(tables, g, s, l, c, 0, 0, pre);                 // ... ends with the ring to l + 1
        Doorbell* db = s.db;
        const uint64_t want = (uint64_t)l + 1;
        pre.nodes.push_back([db, want] { wait_flag(db, want); });  // doorbell_wait: the host ran the pool
        const float* y_dev = y_miss_host;                          // the mapped staging, baked
        pre.nodes.push_back([parts_dev, y_dev, parts_bytes] { std::memcpy(parts_dev, y_dev, parts_bytes); });  // copy_from_mapped
        build_post(tables, g, s, l, c, parts_dev, post);
        for (auto& n : pre.nodes) tg.exec.nodes.push_back(n);
        for (auto& n : post.nodes) tg.exec.nodes.push_back(n);
        if (g.is_qsa_layer((int)l)) ++qsa_index;
    }
    tg.captured = true;
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    return true;
}

bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       SessionPoolFn pool, void* user, float* y_miss_host, HostStream& stream, std::string& err) {
    if (!tg.captured) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    if (s.db == nullptr || s.db->flag == nullptr) { err = "session_run_token: the doorbell has no flag"; return false; }
    ++tg.calls;
    stage_token(g, pos, pos_base, s);
    doorbell_reset(s.db);
    graph_launch(&tg.exec, stream);
    tg.launches = 1;                                    // the whole token: one launch instead of 2 * n_layers
    static const int flush_us = [] {
        const char* e = std::getenv("BALOON_TG_FLUSH_US");
        return e ? std::atoi(e) : 2000;
    }();
    Doorbell* db = s.db;
    auto fail = [&](const std::string& why) {
        err = why;
        db->flag->store((uint64_t)g.n_layers + tg.n_layers, std::memory_order_release);   // release the waits
        stream.synchronize();
        return false;
    };
    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint64_t want = (uint64_t)(l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        while (doorbell_value(db) < want) {
            REF_SPIN_PAUSE();
            if ((++spins & 1023u) != 0) continue;           // one check every 1024 spins
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                last_flush = now;
                ++tg.flushes;
                if (stream.idle() && doorbell_value(db) < want)
                    return fail("session_run_token: layer " + std::to_string(l) + " never rang (graph finished)");
            }
            if (now - t0 > std::chrono::seconds(20))
                return fail("session_run_token: timed out waiting for layer " + std::to_string(l));
        }
        const auto t1 = Clock::now();
        if (pool != nullptr) pool(user, db->x_f, db->ids, db->weights, (int64_t)g.n_embd, s.k, y_miss_host);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        db->flag->store(want, std::memory_order_release);   // the graph's doorbell_wait for layer l passes
        const auto t2 = Clock::now();
        tg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tg.ms_pool += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    stream.synchronize();
    return true;
}

void token_graph_free(TokenGraph& tg) { tg = TokenGraph{}; }

void SessionLoopScratch::free() {
    parts.clear();
    parts.shrink_to_fit();
    k = n_embd = 0;
    y_miss = nullptr;
    parts_bytes = 0;
    probe = HostEvent{};
}

void session_advance_ple(SessionState& s, int32_t token) {
    s.ple_prev[0] = s.ple_prev[1];      // the older predecessor drops out
    s.ple_prev[1] = token;              // the token just processed becomes the newest
    s.ple_token = token;
}

double session_rings_ratio(const SessionGraphs& gr, int64_t n_layers) {
    const int64_t bound = gr.calls_total * n_layers;
    if (bound <= 0) return 0.0;
    return (double)std::min(gr.rings_mid_graph, bound) / (double)bound;
}

double session_token_rate(double ms_per_token) { return ms_per_token > 0 ? 1000.0 / ms_per_token : 0.0; }

}  // namespace core
}  // namespace baloon
