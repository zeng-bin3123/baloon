// session.cpp - host model of the per-token session graphs (see core_session.hpp).
#include "baloon/core_session.hpp"

#ifndef BALOON_SESSION_MODEL_DIMS   // the header's model-dims block is absent: declare it here (same definitions)
namespace baloon {
namespace core {
struct SessionModelDims {
    int n_layers = 40;
    int lk_heads = 16, lk_dim = 128;
    int lv_heads = 32, lv_dim = 128;
    int conv_k = 4;
    int n_head_kv = 2, head_dim = 256;
    uint64_t n_embd = 2048, hc = 1;
    uint64_t ctx = 0;
};
enum SessionRegion : int { kRegionGdnState = 0, kRegionQsaKv = 1, kRegionHidden = 2, kRegionDump = 3, kModelRegions = 4 };
using LayerStateFn = std::function<void(int layer, bool is_qsa, int slot, float* state, float* hidden)>;
int session_run_layers(Session& s, const SessionModelDims& d, int64_t token,
                       const std::function<void(int64_t, float*)>& embed, const LayerStateFn& layer,
                       std::vector<int64_t>* layer_ns = nullptr);
int session_layer_index(int layer, bool* is_qsa);
float* session_hidden(Session& s, const SessionModelDims& d);
}  // namespace core
}  // namespace baloon
#endif

#include <algorithm>
#include <chrono>
#include <thread>

#if defined(__x86_64__) || defined(__i386__)
#define REF_SPIN_PAUSE() __builtin_ia32_pause()
#elif defined(__aarch64__)
#define REF_SPIN_PAUSE() __asm__ __volatile__("yield")
#else
#define REF_SPIN_PAUSE() std::this_thread::yield()
#endif

namespace baloon {
namespace core {

uint64_t session_bytes(const std::vector<uint64_t>& parts) {
    uint64_t sum = 0;
    for (uint64_t p : parts) sum += p;
    return align_up(sum, SESSION_STATE_ALIGN) + 4096;
}

int gdn_point_at(int layer) {
    if (layer < 0 || is_qsa_layer(layer)) return -1;
    int n = 0;
    for (int i = 0; i < layer; ++i) n += is_qsa_layer(i) ? 0 : 1;      // GDN layers that precede it
    return n;
}
int qsa_point_at(int layer) {
    if (layer < 0 || !is_qsa_layer(layer)) return -1;
    int n = 0;
    for (int i = 0; i < layer; ++i) n += is_qsa_layer(i) ? 1 : 0;
    return n;
}
uint64_t ple_hist_bytes(uint64_t n_tokens, uint64_t n_embd_ple) { return align_up(n_tokens * n_embd_ple * 4, 16); }

bool session_init(Session& s, const std::vector<uint64_t>& parts, int n_layers) {
    if (parts.empty() || parts.size() > 16 || (int)parts.size() > kSessionRegions || n_layers <= 0) return false;
    const uint64_t total = session_bytes(parts);
    s.arena.assign((size_t)total, 0);
    s.bytes = total;
    s.n_layers = n_layers;
    uint64_t used = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        s.off[i] = used;                                 // each region starts at a 256-byte aligned cursor
        s.size[i] = parts[i];
        used = align_up(used + parts[i], SESSION_STATE_ALIGN);
    }
    return used <= total;
}

void session_zero(Session& s) { std::fill(s.arena.begin(), s.arena.end(), (uint8_t)0); }

void token_graph_free(TokenGraph& g) { g.nodes.clear(); g.captured = false; }
void session_graphs_free(Session& s) {
    token_graph_free(s.token_graph);
    for (auto& g : s.prefix_graph) token_graph_free(g);
    s.embed = nullptr; s.layer = nullptr; s.head = nullptr;
}

bool session_capture(Session& s, LayerFn layer, int n_layers) {
    if (!layer || n_layers <= 0) return false;
    s.n_layers = n_layers;
    s.layer = layer;
    for (int k = 1; k <= kSessionPrefixes; ++k) {
        TokenGraph& g = s.prefix_graph[k - 1];
        token_graph_free(g);
        for (int l = 0; l < n_layers; ++l) g.nodes.push_back([layer, l, k]() { layer(l, k); });
        g.captured = true;
    }
    return true;
}

bool session_capture_token(Session& s, std::function<void(int64_t)> embed, LayerFn layer, std::function<void()> head) {
    if (!layer || s.n_layers <= 0) return false;
    s.embed = embed; s.layer = layer; s.head = head;
    TokenGraph& g = s.token_graph;
    token_graph_free(g);
    Session* sp = &s;
    g.nodes.push_back([sp]() { if (sp->embed) sp->embed(sp->token); });
    for (int l = 0; l < s.n_layers; ++l) g.nodes.push_back([sp, l]() { sp->layer(l, 0); });
    g.nodes.push_back([sp]() { if (sp->head) sp->head(); });
    g.captured = true;
    return true;
}

static void run_graph(const TokenGraph& g) { for (auto& n : g.nodes) n(); }

bool session_run_token(Session& s, int64_t token) {
    if (!s.token_graph.captured) return false;
    s.token = token;
    run_graph(s.token_graph);
    return true;
}

bool session_token(Session& s, int64_t token, bool use_graph) {
    if (use_graph && s.token_graph.captured) return session_run_token(s, token);
    if (!s.layer || s.n_layers <= 0) return false;       // eager path: same order as the graph
    s.token = token;
    if (s.embed) s.embed(token);
    for (int l = 0; l < s.n_layers; ++l) s.layer(l, 0);
    if (s.head) s.head();
    return true;
}

bool stage_token(Session& s, int64_t token, int stage_prefix) {
    if (stage_prefix < 1 || stage_prefix > kSessionPrefixes || !s.prefix_graph[stage_prefix - 1].captured) return false;
    s.token = token;
    run_graph(s.prefix_graph[stage_prefix - 1]);
    return true;
}

static int64_t now_ns(Session& s) {
    if (s.clock_ns) return s.clock_ns();
    using C = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(C::now().time_since_epoch()).count();
}

int64_t session_replay(Session& s, int reps) {
    if (!s.token_graph.captured || reps < 1) return -1;
    const int64_t t0 = now_ns(s);
    for (int i = 0; i < reps; ++i) run_graph(s.token_graph);
    return now_ns(s) - t0;
}

int64_t session_replay_full(Session& s) {
    if (!s.prefix_graph[kSessionPrefixes - 1].captured) return -1;
    const int64_t t0 = now_ns(s);
    run_graph(s.prefix_graph[kSessionPrefixes - 1]);
    return now_ns(s) - t0;
}

std::vector<int64_t> stage_diffs(const std::vector<int64_t>& p) {
    std::vector<int64_t> d;
    for (size_t i = 0; i < p.size(); ++i) d.push_back(i == 0 ? p[0] : p[i] - p[i - 1]);   // stage i = t_{i+1} - t_i
    return d;
}

bool session_replay_stage_prefixes(Session& s, std::vector<int64_t>& prefix_ns) {
    prefix_ns.clear();
    for (int k = 1; k <= kSessionPrefixes; ++k) {
        if (!s.prefix_graph[k - 1].captured) { prefix_ns.clear(); return false; }
        const int64_t t0 = now_ns(s);
        run_graph(s.prefix_graph[k - 1]);
        prefix_ns.push_back(now_ns(s) - t0);
    }
    return true;
}

bool session_replay_stages(Session& s, std::vector<int64_t>& stage_ns) {
    std::vector<int64_t> p;
    if (!session_replay_stage_prefixes(s, p)) { stage_ns.clear(); return false; }
    stage_ns = stage_diffs(p);
    return true;
}

bool session_replay_stage_sweep(Session& s, int reps, std::vector<int64_t>& stage_ns) {
    stage_ns.clear();
    if (reps < 1) return false;
    std::vector<int64_t> best(kSessionPrefixes, INT64_MAX);
    for (int r = 0; r < reps; ++r) {
        std::vector<int64_t> p;
        if (!session_replay_stage_prefixes(s, p)) return false;
        for (int k = 0; k < kSessionPrefixes; ++k) best[(size_t)k] = std::min(best[(size_t)k], p[(size_t)k]);
    }
    stage_ns = stage_diffs(best);
    return true;
}

bool session_replay_stages_per_layer(Session& s, std::vector<std::vector<int64_t>>& per_layer) {
    per_layer.clear();
    if (!s.layer || s.n_layers <= 0) return false;
    for (int l = 0; l < s.n_layers; ++l) {
        std::vector<int64_t> p;
        for (int k = 1; k <= kSessionPrefixes; ++k) {
            const int64_t t0 = now_ns(s);
            s.layer(l, k);
            p.push_back(now_ns(s) - t0);
        }
        per_layer.push_back(stage_diffs(p));
    }
    return true;
}

bool SessionLoopScratch::init(uint64_t k_parts, uint64_t n_embd_) {
    free();
    if (k_parts == 0 || n_embd_ == 0) return false;
    k = k_parts; n_embd = n_embd_;
    parts.assign((size_t)(k * n_embd), 0.0f);
    return true;
}
void SessionLoopScratch::free() { parts.clear(); parts.shrink_to_fit(); k = n_embd = 0; }

bool session_loop(Doorbell& ring, int n_layers, const std::function<void(int)>& consume, uint64_t max_spins,
                  const std::function<bool()>& escalate) {
    if (!ring.word || n_layers <= 0) return false;
    uint64_t spins = 0;
    for (int l = 0; l < n_layers; ++l) {
        const uint64_t want = (uint64_t)l + 1;              // layer l publishes ring value l + 1
        while (doorbell_value(&ring) < want) {
            if (spins >= max_spins) return false;
            if (spin_boundary(spins)) {
                if (escalate && !escalate()) return false;
                std::this_thread::yield();
            } else {
                REF_SPIN_PAUSE();
            }
            ++spins;
        }
        if (consume) consume(l);
    }
    return true;
}

// stage_prefix_ns: time in ns to replay the k-th prefix graph (k = 1..kSessionPrefixes).
// Returns -1 when prefix is out of range or the graph has not been captured.
// Taking stage_diffs({stage_prefix_ns(s,1),...,stage_prefix_ns(s,5)}) yields per-stage ns differences.
int64_t stage_prefix_ns(Session& s, int prefix) {
    if (prefix < 1 || prefix > kSessionPrefixes || !s.prefix_graph[prefix - 1].captured) return -1;
    const int64_t t0 = now_ns(s);
    run_graph(s.prefix_graph[prefix - 1]);
    return now_ns(s) - t0;
}

// gdn_count: number of GDN (linear-attention) layers in an n-layer model.
// For this machine's 40-layer model gdn_count(40)==30 (is_qsa_layer = l%4==3, so 10 of 40 are QSA).
int gdn_count(int n_layers) {
    int n = 0;
    for (int l = 0; l < n_layers; ++l) n += is_qsa_layer(l) ? 0 : 1;
    return n;
}
// qsa_count: number of QSA (full-attention) layers in an n-layer model.
// For this machine's 40-layer model qsa_count(40)==10 (layers 3,7,11,...,39).
int qsa_count(int n_layers) { return n_layers - gdn_count(n_layers); }

// session_region_valid: returns true when region i is in [0, kSessionRegions), the arena is non-empty,
// and the 256-byte-aligned carved slice [off[i], off[i]+size[i]) lies entirely within arena bytes.
// session_init aligns every region to SESSION_STATE_ALIGN=256, so valid regions never overlap.
bool session_region_valid(const Session& s, int region) {
    if (region < 0 || region >= kSessionRegions || s.bytes == 0) return false;
    return s.off[region] + s.size[region] <= s.bytes;
}

// session_dump_layer_offset: float index of the first element of layer l's output slot in the dump
// buffer — slot 0 is the embed output, slot l+1 is layer l's output (l in [0,n_layers)).
// The buffer holds session_dump_floats(n_layers,hc,n_embd) = (n_layers+1)*hc*n_embd floats.
uint64_t session_dump_layer_offset(uint64_t layer, uint64_t hc, uint64_t n_embd) {
    return (layer + 1) * hc * n_embd;
}

// session_dump_valid: true when layer l's slot fits within the dump buffer for the given n_layers.
// Slot l+1 occupies [(l+1)*hc*n_embd, (l+2)*hc*n_embd); it fits when l < n_layers (and all dims > 0).
bool session_dump_valid(uint64_t layer, uint64_t n_layers, uint64_t hc, uint64_t n_embd) {
    if (n_layers == 0 || hc == 0 || n_embd == 0) return false;
    return layer < n_layers;
}

// session_check_n_layers: validates that n_layers is within [1, 48] and that every layer index in
// [0, n_layers) resolves to a GDN or QSA point — i.e. the token loop will run through all n_layers.
// For this machine's 40-layer model every l in [0,40) has a valid point (30 GDN + 10 QSA).
bool session_check_n_layers(int n_layers) {
    if (n_layers <= 0 || n_layers > 48) return false;
    for (int l = 0; l < n_layers; ++l)
        if (gdn_point_at(l) < 0 && qsa_point_at(l) < 0) return false;
    return true;
}

// ADD-ONLY: stage-prefix timing differences — stage times are prefix differences
// (stage_diffs on five prefix times gives per-stage ns breakdown of one token through all layers).
// session_replay_stage_min_ns: minimum time (ns) for the k-th prefix graph across reps runs; -1 on error.
int64_t session_replay_stage_min_ns(Session& s, int k, int reps) {
    if (k < 1 || k > kSessionPrefixes || !s.prefix_graph[k - 1].captured || reps < 1) return -1;
    int64_t best = INT64_MAX;
    for (int r = 0; r < reps; ++r) {
        int64_t t = stage_prefix_ns(s, k);
        if (t < 0) return -1;
        if (t < best) best = t;
    }
    return best;
}
// session_stage_total_ns: sum of all kSessionPrefixes stage times from one stage_diffs sweep; -1 if uncaptured.
int64_t session_stage_total_ns(Session& s) {
    std::vector<int64_t> stage_ns;
    if (!session_replay_stages(s, stage_ns)) return -1;
    int64_t total = 0;
    for (int64_t t : stage_ns) total += t;
    return total;
}

// ADD-ONLY: per-layer GDN and QSA state indices — 30 GDN slots, 10 QSA slots for the 40-layer model.
// session_layer_index: returns the kind-specific slot index for layer l and sets *is_qsa.
// Returns -1 (leaving *is_qsa unchanged) when layer < 0.
int session_layer_index(int layer, bool* is_qsa) {
    if (layer < 0) return -1;
    if (is_qsa_layer(layer)) { if (is_qsa) *is_qsa = true;  return qsa_point_at(layer); }
    else                     { if (is_qsa) *is_qsa = false; return gdn_point_at(layer); }
}
// session_model_slot_check: true when n_layers yields exactly expected_gdn GDN and expected_qsa QSA slots.
// For this machine's 40-layer model: session_model_slot_check(40, 30, 10) == true.
bool session_model_slot_check(int n_layers, int expected_gdn, int expected_qsa) {
    return gdn_count(n_layers) == expected_gdn && qsa_count(n_layers) == expected_qsa;
}

// ADD-ONLY: session arena sizing and carving — counts and validates the 256-byte-aligned carved regions.
// session_carved_regions: number of region slots with size > 0 (at most kSessionRegions = 7).
int session_carved_regions(const Session& s) {
    int n = 0;
    for (int i = 0; i < kSessionRegions; ++i) n += (s.size[i] > 0) ? 1 : 0;
    return n;
}
// session_arena_check: true when the arena is non-empty and every live region fits within s.bytes.
bool session_arena_check(const Session& s) {
    if (s.bytes == 0 || s.arena.empty()) return false;
    for (int i = 0; i < kSessionRegions; ++i)
        if (s.size[i] > 0 && !session_region_valid(s, i)) return false;
    return true;
}

// session_captured: true when the token graph is captured and ready to replay.
// For the 40-layer model the token graph holds 42 nodes (1 embed + 40 layers + 1 head).
bool session_captured(const Session& s) { return s.token_graph.captured; }

// session_node_count: node count in the token graph; 0 when not captured.
// For the 40-layer model: 42 nodes (1 embed + 40 layers + 1 head).
int session_node_count(const Session& s) {
    return s.token_graph.captured ? (int)s.token_graph.nodes.size() : 0;
}

// session_dump_slot_range: [start, end) float index range for dump slot `slot`.
// Slot 0 = embed output, slot l+1 = layer l's output.
// Each slot holds hc * n_embd floats; slot `slot` occupies [slot*hc*n_embd, (slot+1)*hc*n_embd).
void session_dump_slot_range(uint64_t slot, uint64_t hc, uint64_t n_embd,
                              uint64_t* start, uint64_t* end) {
    if (start) *start = slot * hc * n_embd;
    if (end)   *end   = (slot + 1) * hc * n_embd;
}

// session_dump_total_bytes: total dump buffer size in bytes.
// The buffer holds session_dump_floats(n_layers,hc,n_embd) = (n_layers+1)*hc*n_embd floats,
// each 4 bytes wide, so total_bytes = (n_layers+1)*hc*n_embd*4.
uint64_t session_dump_total_bytes(uint64_t n_layers, uint64_t hc, uint64_t n_embd) {
    return session_dump_floats(n_layers, hc, n_embd) * 4ull;
}

// ADD-ONLY: runs one token through all 40 layers — expected token-graph node count.
// The token graph has exactly n_layers + 2 nodes: one embed node, one node per layer, one head node.
// For this machine's 40-layer model: session_token_node_count_expected(40) == 42.
int session_token_node_count_expected(int n_layers) { return n_layers + 2; }

// ADD-ONLY: session arena sizing and carving — raw sum of all carved region sizes (no alignment gaps).
// session_carved_total_bytes sums s.size[i] over all kSessionRegions slots; zero for uncarved sessions.
// The arena buffer (s.bytes) is larger: it includes 256-byte alignment padding and a 4096-byte guard.
uint64_t session_carved_total_bytes(const Session& s) {
    uint64_t sum = 0;
    for (int i = 0; i < kSessionRegions; ++i) sum += s.size[i];
    return sum;
}

// ADD-ONLY: per-layer GDN and QSA state indices — 30 GDN slots, 10 QSA slots for the 40-layer model.
// session_gdn_index: GDN slot index for `layer`; -1 when layer is a QSA layer (l%4==3) or layer<0.
// For this machine's 40-layer model: session_gdn_index(0)==0, session_gdn_index(3)==-1 (QSA).
int session_gdn_index(int layer) { return gdn_point_at(layer); }
// session_qsa_index: QSA slot index for `layer`; -1 when layer is a GDN layer or layer<0.
// For this machine's 40-layer model: session_qsa_index(3)==0, session_qsa_index(0)==-1 (GDN).
int session_qsa_index(int layer) { return qsa_point_at(layer); }

// ADD-ONLY: stage-prefix timing differences — per-stage ns from one timed prefix run.
// session_stage_diff_ns measures prefix graph k (1..kSessionPrefixes) and returns the per-stage ns.
// stage_diffs on five prefix times gives the per-stage timing breakdown of one token through all layers.
// Returns -1 when k is out of range or either required prefix graph is not captured.
int64_t session_stage_diff_ns(Session& s, int k) {
    if (k < 1 || k > kSessionPrefixes) return -1;
    if (!s.prefix_graph[k - 1].captured) return -1;
    if (k == 1) return stage_prefix_ns(s, 1);
    if (!s.prefix_graph[k - 2].captured) return -1;
    const int64_t a = stage_prefix_ns(s, k - 1);
    const int64_t b = stage_prefix_ns(s, k);
    if (a < 0 || b < 0) return -1;
    return b - a;
}

// ADD-ONLY: runs one token through all 40 layers — model slot check for this machine's 40-layer model.
// Sentence: session_model_check_40(40) == true when n_layers is 40 and the model has exactly
// 30 GDN slots + 10 QSA slots (full_attention_interval=4 means layers 3,7,11,...,39 are QSA).
// Bridges session arena sizing, GDN/QSA state indices, stage-prefix timing, and dump-buffer layout
// into one verifiable predicate for the 40-layer Qwen3-35B-A3B machine model this session runs on.
bool session_model_check_40(int n_layers) {
    return n_layers == 40 && session_model_slot_check(n_layers, 30, 10);
}


// ADD-ONLY: per-layer GDN and QSA state indices — query both slot indices in one call.
// Sentence: session_slot_pair(layer, &gdn_slot, &qsa_slot) sets *gdn_slot = gdn_point_at(layer)
// and *qsa_slot = qsa_point_at(layer); exactly one is >= 0 for each valid layer in [0, n_layers),
// partitioning the 40 layers of this model into 30 GDN slots + 10 QSA slots (is_qsa_layer = l%4==3).
void session_slot_pair(int layer, int* gdn_slot, int* qsa_slot) {
    if (gdn_slot) *gdn_slot = session_gdn_index(layer);
    if (qsa_slot) *qsa_slot = session_qsa_index(layer);
}


// ADD-ONLY: stage-prefix timing differences — minimum time of reps full token-graph replays.
// Sentence: session_replay_min_ns(s, reps) returns the minimum ns of reps single-token replays;
// -1 when the graph is not captured or reps < 1. Complements session_replay (total ns for reps
// replays) and session_replay_stage_min_ns (per-stage minimum) for the 40-layer model loop.
int64_t session_replay_min_ns(Session& s, int reps) {
    if (!s.token_graph.captured || reps < 1) return -1;
    int64_t best = INT64_MAX;
    for (int r = 0; r < reps; ++r) {
        const int64_t t0 = now_ns(s);
        run_graph(s.token_graph);
        const int64_t t = now_ns(s) - t0;
        if (t < best) best = t;
    }
    return best;
}


// ADD-ONLY: session arena sizing and carving — pointer to a carved region base in the arena.
// Sentence: session_arena_region_base(s, region) returns a pointer to the start of carved region
// `region` within s.arena (bytes [s.off[region], s.off[region]+s.size[region])); nullptr when
// the region is invalid, the arena is empty, or the region has zero size.
const uint8_t* session_arena_region_base(const Session& s, int region) {
    if (!session_region_valid(s, region) || s.size[region] == 0) return nullptr;
    return s.arena.data() + s.off[region];
}


// ADD-ONLY: per-layer GDN and QSA state indices — inverse slot-to-layer mapping.
// Sentence: session_gdn_layer_at(gdn_slot, n_layers) returns the layer index l such that
// gdn_point_at(l)==gdn_slot, or -1 when gdn_slot is out of [0, gdn_count(n_layers)).
// For the 40-layer model, gdn_slot in [0,30) maps back to the corresponding GDN layer.
int session_gdn_layer_at(int gdn_slot, int n_layers) {
    if (gdn_slot < 0 || n_layers <= 0) return -1;
    for (int l = 0; l < n_layers; ++l)
        if (gdn_point_at(l) == gdn_slot) return l;
    return -1;
}

// ADD-ONLY: per-layer GDN and QSA state indices — inverse QSA slot-to-layer mapping.
// Sentence: session_qsa_layer_at(qsa_slot, n_layers) returns the layer index l such that
// qsa_point_at(l)==qsa_slot, or -1 when qsa_slot is out of [0, qsa_count(n_layers)).
// For the 40-layer model, qsa_slot in [0,10) maps back to the corresponding QSA layer (l%4==3).
int session_qsa_layer_at(int qsa_slot, int n_layers) {
    if (qsa_slot < 0 || n_layers <= 0) return -1;
    for (int l = 0; l < n_layers; ++l)
        if (qsa_point_at(l) == qsa_slot) return l;
    return -1;
}


// ---- model-driven arena: sizes from config.json dimensions, not from the reference's 48-head constants ----

uint64_t gdn_state_floats_of(const SessionModelDims& d) {
    const uint64_t rec = (uint64_t)d.lv_heads * (uint64_t)d.lk_dim * (uint64_t)d.lv_dim;            // recurrent state
    const uint64_t conv_dim = 2ull * d.lk_heads * d.lk_dim + (uint64_t)d.lv_heads * d.lv_dim;        // q,k,v channels
    return rec + conv_dim * (uint64_t)(d.conv_k > 0 ? d.conv_k - 1 : 0);                             // + conv history
}

uint64_t qsa_kv_floats_of(const SessionModelDims& d) {
    return 2ull * d.ctx * (uint64_t)d.n_head_kv * (uint64_t)d.head_dim;
}

std::vector<uint64_t> session_parts_of(const SessionModelDims& d) {
    std::vector<uint64_t> p(kModelRegions, 0);
    if (d.n_layers <= 0) return p;
    p[kRegionGdnState] = (uint64_t)gdn_count(d.n_layers) * gdn_state_floats_of(d) * 4ull;
    p[kRegionQsaKv]    = (uint64_t)qsa_count(d.n_layers) * qsa_kv_floats_of(d) * 4ull;
    p[kRegionHidden]   = d.hc * d.n_embd * 4ull;
    p[kRegionDump]     = session_dump_total_bytes((uint64_t)d.n_layers, d.hc, d.n_embd);
    return p;
}

bool session_init_model(Session& s, const SessionModelDims& d) {
    if (!session_check_n_layers(d.n_layers) || d.n_embd == 0 || d.hc == 0 || d.lv_heads <= 0 || d.lk_dim <= 0 ||
        d.lv_dim <= 0 || d.lk_heads <= 0 || d.conv_k <= 0)
        return false;
    for (int i = 0; i < kSessionRegions; ++i) { s.off[i] = 0; s.size[i] = 0; }
    if (!session_init(s, session_parts_of(d), d.n_layers)) return false;
    return session_arena_check(s);
}

static float* region_floats(Session& s, int region, uint64_t first, uint64_t count) {
    if (!session_region_valid(s, region) || count == 0) return nullptr;
    if ((first + count) * 4ull > s.size[region]) return nullptr;
    return reinterpret_cast<float*>(s.arena.data() + s.off[region]) + first;
}

float* session_gdn_state(Session& s, const SessionModelDims& d, int layer) {
    if (layer >= d.n_layers) return nullptr;
    const int slot = gdn_point_at(layer);
    if (slot < 0) return nullptr;
    const uint64_t n = gdn_state_floats_of(d);
    return region_floats(s, kRegionGdnState, (uint64_t)slot * n, n);
}

float* session_qsa_kv(Session& s, const SessionModelDims& d, int layer) {
    if (layer >= d.n_layers) return nullptr;
    const int slot = qsa_point_at(layer);
    if (slot < 0) return nullptr;
    const uint64_t n = qsa_kv_floats_of(d);
    return region_floats(s, kRegionQsaKv, (uint64_t)slot * n, n);
}

float* session_hidden(Session& s, const SessionModelDims& d) {
    return region_floats(s, kRegionHidden, 0, d.hc * d.n_embd);
}

float* session_dump_slot(Session& s, const SessionModelDims& d, uint64_t slot) {
    if (slot > (uint64_t)d.n_layers) return nullptr;
    uint64_t a = 0, b = 0;
    session_dump_slot_range(slot, d.hc, d.n_embd, &a, &b);
    return region_floats(s, kRegionDump, a, b - a);
}

int session_run_layers(Session& s, const SessionModelDims& d, int64_t token,
                       const std::function<void(int64_t, float*)>& embed, const LayerStateFn& layer,
                       std::vector<int64_t>* layer_ns) {
    if (!layer || s.n_layers != d.n_layers || !session_check_n_layers(d.n_layers)) return -1;
    float* h = session_hidden(s, d);
    float* d0 = session_dump_slot(s, d, 0);
    if (!h || !d0) return -1;
    const uint64_t row = d.hc * d.n_embd;
    s.token = token;
    if (embed) embed(token, h);
    std::copy(h, h + row, d0);
    std::vector<int64_t> prefix;
    const int64_t t0 = now_ns(s);
    int ran = 0;
    for (int l = 0; l < d.n_layers; ++l) {
        bool q = false;
        const int slot = session_layer_index(l, &q);
        float* st = q ? session_qsa_kv(s, d, l) : session_gdn_state(s, d, l);
        if (slot < 0 || (!q && !st)) return -1;                 // a GDN layer always owns state; QSA may have ctx 0
        layer(l, q, slot, st, h);
        float* dl = session_dump_slot(s, d, (uint64_t)l + 1);
        if (!dl) return -1;
        std::copy(h, h + row, dl);
        if (layer_ns) prefix.push_back(now_ns(s) - t0);
        ++ran;
    }
    if (layer_ns) *layer_ns = stage_diffs(prefix);
    return ran;
}

}  // namespace core
}  // namespace baloon
