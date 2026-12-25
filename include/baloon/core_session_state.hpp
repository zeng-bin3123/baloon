// core_session_state.hpp - per-session state: the reference SessionState (arena carve, per-layer GDN state, the QSA
// states and their per-token staging, MoE/block buffers, PLE history) and SessionGraphs (pre/post per layer, the split
// captures), plus the legacy members the earlier host model used.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "baloon/core_hit_hook.hpp"
#include "baloon/core_layout.hpp"
#include "baloon/core_session.hpp"

namespace baloon {
namespace core {

// Router pool callbacks: single token (layer, experts[k] -> out) and a multi-token window (rows * k experts).
using PoolFn = std::function<bool(int layer, const int32_t* experts, int k, float* out)>;
using PoolMultiFn = std::function<bool(int layer, const int32_t* experts, int rows, int k, float* out)>;

// The captured graphs of one session: the full token graph and the five prefix graphs.
struct SessionGraphs {
    bool captured() const { return token.captured; }
    TokenGraph token;
    TokenGraph prefix[kSessionPrefixes];
    void free_all() { token_graph_free(token); for (auto& g : prefix) token_graph_free(g); }
    // reference: TWO graphs per layer split at the router, `pre` ending with the doorbell rung, `post` combining
    std::vector<HostGraph> execs;            // pre[l]
    std::vector<HostGraph> posts;            // post[l]
    int64_t n = 0;
    bool layers_captured = false;            // reference `captured`
    float* parts_dev = nullptr;              // the parts buffer the post graphs baked in
    int64_t rings_mid_graph = 0;
    double ms_to_ring = 0;
    std::vector<HostGraph> preP[kSessionPrefixes];   // stage prefixes 1..5 (split)
    std::vector<HostGraph> preA;             // half 1: the mixer
    std::vector<HostGraph> preB;             // half 2: FFN front + router
    bool split_captured = false;
    int64_t calls_total = 0;
    int64_t launches = 0;                    // graph launches of the last loop / replay call (96 / 48 / 96 at 48 layers)
    double ms_host = 0;
};

// One QSA layer's per-token staging: what the captured H2D copies read FROM (the graph bakes the source pointer).
struct QsaStage {
    int32_t host_step[4] = {0, 0, 0, 0};    // pos, n_kv, n_bid, width
    std::vector<int32_t> host_pos;          // n_head entries of pos_base + pos
    float* cos_tab = nullptr;               // the RoPE table: carved in state 0, borrowed by the others
    float* sin_tab = nullptr;
    int32_t* step_dev = nullptr;
    int32_t* pos_dev = nullptr;
};

// The layer's weights and kernels, as the session sees them: hooks per (layer, half of the split).  The reference
// passes a WeightTable to block_layer_pre/post; here the table hands back the hooks those two call.
struct SessionLayerCtx {
    int layer = 0;
    int stage_prefix = 0, half = 0;
    float* gdn_state = nullptr;             // the slice this layer owns (baked at capture)
    float* gdn_conv_state = nullptr;
    QsaState* qsa = nullptr;                // this layer's QSA state (state 0 for a GDN layer)
    QsaStage* stage = nullptr;
    const float* parts = nullptr;           // post only: the pool's answer the combine reads
};
struct SessionTables {
    std::function<BlockHooks(const SessionLayerCtx&)> pre;
    std::function<BlockHooks(const SessionLayerCtx&)> post;
};

struct SessionState {
    Session session;
    ModelGeometry geom;
    SessionGraphs graphs;
    TokenHits hits;
    HitFn hit;                                   // notified per routed pick when set
    int64_t position = 0;
    // reference SessionState
    int64_t max_cells = 0;
    GdnBuffers gdn;
    float* gdn_state = nullptr;             // (n_gdn_layers, gdn_state_floats)
    float* gdn_cur_state = nullptr;         // what gdn_point_at selected (reference s.gdn.state)
    float* gdn_cur_conv = nullptr;          // (reference s.gdn.conv_state)
    std::vector<QsaState> qsa_states;       // one per QSA layer
    std::vector<QsaStage> qsa_stage;
    uint8_t* qsa_state_arena = nullptr;
    QsaBuffers qsa_bufs;
    uint8_t* qsa_buf_arena = nullptr;
    MoEBuffers moe;
    uint8_t* moe_arena = nullptr;
    BlockBuffers block;
    uint8_t* block_arena = nullptr;
    float* R = nullptr;                     // block region 1: the hc residual streams
    int64_t k = 10;
    Doorbell* db = nullptr;
    int32_t ple_prev[2] = {-1, -1};
    int32_t ple_token = -1;
    float* ple_hist = nullptr;
    PleRun ple;
    bool init(const std::vector<uint64_t>& parts) { return session_init(session, parts, geom.n_layers) && check_all(geom); }
    void pick(HitPhase ph, int layer, int expert) { if (hit) hit(ph, layer, expert); }
    void reset() { session_zero(session); hits.clear(); position = 0; }
};

// ---- port of the reference src/core/session.cpp ------------------------------------------------------------------------
constexpr int kPleHist = 9;                 // NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE
constexpr int64_t kQsaNRot = 64;            // rotated dims of head_dim (NEOX pairs)
uint64_t gdn_state_floats(const ModelGeometry& g);
uint64_t ple_hist_bytes(const ModelGeometry& g);
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope);
uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k);
uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s);
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, HostStream& stream);
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s);
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s);

bool session_token(const SessionTables& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                   const float* parts, HostStream& stream, bool sync_every_layer, std::string& err);
bool session_capture(const SessionTables& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split = false);
bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    HostStream& stream, std::string& err);
bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                         HostStream& stream, std::string& err);
bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, HostStream& stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err);
bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, HostStream& stream, int k, double& ms, std::string& err);
bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                           HostStream& stream, double& ms_mixer, double& ms_ffn, double& ms_post, std::string& err);
bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, HostStream& stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err);
void session_graphs_free(SessionGraphs& gr);

// The CPU expert pool: (user, x_f, ids, weights, n_embd, k, out) -> out holds k rows of n_embd.
using SessionPoolFn = void (*)(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                               int64_t k, float* out);
enum class LoopHitPhase : int { Launch = 0, Combine = 1 };
using SessionHitFn = void (*)(void* user, HostStream& stream, LoopHitPhase phase, const int32_t* ids, int64_t k);

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  SessionPoolFn pool, SessionHitFn hits, void* user, bool overlap, HostStream& stream, std::string& err,
                  float* dump_layers = nullptr, SessionLoopScratch* scratch = nullptr);

bool session_capture_token(const SessionTables& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err);
bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       SessionPoolFn pool, void* user, float* y_miss_host, HostStream& stream, std::string& err);

// Staging allocations the loop has made: one per SessionLoopScratch::init.  Without a scratch the loop builds one per
// token (and frees it, a sync per token); with one, the caller's single init is the only allocation.
int64_t session_loop_allocs();
// The driver's per-token step of the PLE window: ple_prev holds the last two tokens, oldest first, -1 where none.
void session_advance_ple(SessionState& s, int32_t token);
// rings_mid_graph counts at most one ring per layer per loop call, so this ratio is in [0, 1].
double session_rings_ratio(const SessionGraphs& gr, int64_t n_layers);
// Tokens per second for a measured per-token time (the rate the program prints).
double session_token_rate(double ms_per_token);
}  // namespace core
}  // namespace baloon
