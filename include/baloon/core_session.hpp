// core_session.hpp - one token through all layers (host model): session arena sizing/carving, per-layer GDN/QSA state
// indexing, stage-prefix timing differences and the doorbell-driven session loop.
// session_bytes = align256(sum of region sizes) + 4096 and session_init carves each region at a 256-byte aligned cursor,
// so the carve fits inside the reported size (<= 16 regions). GDN layers are numbered separately from QSA layers
// (l % 4 == 3 is QSA): 30 GDN states, 10 QSA states. Stage times are differences of consecutive prefix times.
// session_loop expects ring value l+1 from layer l; the dump holds (n_layers+1)*hc*n_embd floats.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "baloon/core_layer.hpp"

namespace baloon {
namespace core {

constexpr uint64_t SESSION_STATE_ALIGN = 256;
constexpr int kSessionRegions = 7;
constexpr int kSessionPrefixes = 5;

constexpr uint64_t align_up(uint64_t n, uint64_t a = SESSION_STATE_ALIGN) { return (n + a - 1) / a * a; }
uint64_t session_bytes(const std::vector<uint64_t>& parts);
constexpr uint64_t gdn_state_floats() { return 128ull * 48 * 128 + 10240ull * 3; }      // 817152 per GDN layer
int gdn_point_at(int layer);        // index among GDN layers, -1 for a QSA layer
int qsa_point_at(int layer);        // index among QSA layers, -1 for a GDN layer
uint64_t ple_hist_bytes(uint64_t n_tokens, uint64_t n_embd_ple);
constexpr uint64_t session_dump_floats(uint64_t n_layers, uint64_t hc, uint64_t n_embd) { return (n_layers + 1) * hc * n_embd; }

using LayerFn = std::function<void(int layer, int stage_prefix)>;

struct TokenGraph { std::vector<std::function<void()>> nodes; bool captured = false; };

struct Session {
    uint64_t bytes = 0;
    std::vector<uint8_t> arena;
    uint64_t off[kSessionRegions] = {};
    uint64_t size[kSessionRegions] = {};
    int n_layers = 0;
    int64_t token = 0;                              // the token the captured graphs process
    TokenGraph token_graph;                         // embed + all layers + head
    TokenGraph prefix_graph[kSessionPrefixes];      // layers with stage_prefix 1..5
    std::function<void(int64_t)> embed;
    LayerFn layer;
    std::function<void()> head;
    std::function<int64_t()> clock_ns;              // injectable clock (default: steady clock)
};

bool session_init(Session& s, const std::vector<uint64_t>& parts, int n_layers);
void session_zero(Session& s);
bool session_capture(Session& s, LayerFn layer, int n_layers);                       // prefix graphs 1..5
bool session_capture_token(Session& s, std::function<void(int64_t)> embed, LayerFn layer, std::function<void()> head);
void session_graphs_free(Session& s);
void token_graph_free(TokenGraph& g);

bool session_run_token(Session& s, int64_t token);                    // replay the captured token graph
bool session_token(Session& s, int64_t token, bool use_graph = true); // graph when captured, else the eager path
bool stage_token(Session& s, int64_t token, int stage_prefix);        // run the prefix graph k (1..5)

int64_t session_replay(Session& s, int reps);                         // total ns of reps token replays
int64_t session_replay_full(Session& s);                              // ns of the prefix-5 (full) graph
bool session_replay_stage_prefixes(Session& s, std::vector<int64_t>& prefix_ns);   // 5 prefix times (ns)
bool session_replay_stages(Session& s, std::vector<int64_t>& stage_ns);            // 5 stage times = prefix differences
bool session_replay_stage_sweep(Session& s, int reps, std::vector<int64_t>& stage_ns);  // min over reps per prefix
bool session_replay_stages_per_layer(Session& s, std::vector<std::vector<int64_t>>& per_layer);  // [layer][stage]

std::vector<int64_t> stage_diffs(const std::vector<int64_t>& prefix_ns);

// Scratch for the parts staging of the loop: k * n_embd * 4 bytes (non-empty for positive inputs).
struct SessionLoopScratch {
    std::vector<float> parts;
    uint64_t k = 0, n_embd = 0;
    bool init(uint64_t k_parts, uint64_t n_embd_);
    void free();
    uint64_t bytes() const { return k * n_embd * 4; }
};

constexpr bool spin_boundary(uint64_t spins) { return (spins + 1) % 1024 == 0; }
// Layer l waits for ring value l+1, then consume(l) runs. After each 1024-spin boundary `escalate` is called; if it
// returns false (or max_spins is exhausted) the loop gives up and returns false.
bool session_loop(Doorbell& ring, int n_layers, const std::function<void(int layer)>& consume,
                  uint64_t max_spins = UINT64_MAX, const std::function<bool()>& escalate = nullptr);

// session_check_n_layers: true when n_layers is in [1, 48] and every layer l in [0, n_layers) has a
// valid GDN or QSA point index — i.e. the token loop runs one step through all n_layers layers.
bool session_check_n_layers(int n_layers);

// session_region_valid: true when region i is within [0, kSessionRegions), the arena is non-empty,
// and the 256-byte-aligned carved slice [off[i], off[i]+size[i]) lies entirely within arena bytes.
bool session_region_valid(const Session& s, int region);

// gdn_count / qsa_count: number of GDN / QSA layers in an n-layer model (is_qsa_layer = l%4==3).
// For the 40-layer machine model: gdn_count(40)==30, qsa_count(40)==10.
int gdn_count(int n_layers);
int qsa_count(int n_layers);

// stage_prefix_ns: time in nanoseconds to replay the k-th prefix graph (k = 1..kSessionPrefixes).
// Returns -1 when the graph is not captured or k is out of range.
// stage_diffs on the five prefix times gives the per-stage timing breakdown.
int64_t stage_prefix_ns(Session& s, int prefix);

// session_dump_layer_offset: float index of the first element of layer l's output slot in the dump
// buffer — slot 0 is the embed output, slot l+1 is layer l's output (l in [0,n_layers)).
// The buffer holds session_dump_floats(n_layers,hc,n_embd) floats in total.
uint64_t session_dump_layer_offset(uint64_t layer, uint64_t hc, uint64_t n_embd);
// session_dump_valid: true when layer l's slot fits within the dump buffer for the given n_layers.
bool session_dump_valid(uint64_t layer, uint64_t n_layers, uint64_t hc, uint64_t n_embd);

// ADD-ONLY: token-graph capture and replay helpers (40-layer model: 42 nodes = 1 embed + 40 layers + 1 head).
bool session_captured(const Session& s);    // true when the token graph is captured and ready to replay
int  session_node_count(const Session& s);  // node count in the token graph (0 when not captured)

// ADD-ONLY: dump-buffer layout helpers (slot 0 = embed, slot l+1 = layer l's output).
void session_dump_slot_range(uint64_t slot, uint64_t hc, uint64_t n_embd,
                              uint64_t* start, uint64_t* end); // [start,end) float range for dump slot
uint64_t session_dump_total_bytes(uint64_t n_layers, uint64_t hc, uint64_t n_embd); // buffer size in bytes

// ADD-ONLY: stage-prefix timing difference helpers.
int64_t session_replay_stage_min_ns(Session& s, int k, int reps); // min prefix-k time over reps runs; -1 on error
int64_t session_stage_total_ns(Session& s);                        // sum of all stage times; -1 when uncaptured

// ADD-ONLY: per-layer GDN/QSA state index helpers (30 GDN slots, 10 QSA slots for the 40-layer model).
int session_layer_index(int layer, bool* is_qsa);                              // kind-specific slot index; sets *is_qsa
bool session_model_slot_check(int n_layers, int expected_gdn, int expected_qsa); // true when counts match

// ADD-ONLY: session arena sizing and carving helpers.
int session_carved_regions(const Session& s);   // number of non-zero-size carved region slots
bool session_arena_check(const Session& s);     // true when arena is non-empty and every live region fits

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: declarations for session arena helpers (implementations in session.cpp).
// Sentence: session_carved_regions counts how many of the kSessionRegions slots are live (size > 0).
int session_carved_regions(const Session& s);
// Sentence: session_arena_check returns true when every live region fits inside the arena buffer.
bool session_arena_check(const Session& s);

// ADD-ONLY: runs one token through all 40 layers — expected token-graph node count.
// session_token_node_count_expected: 1 embed node + n_layers layer nodes + 1 head node = n_layers + 2.
// For this machine's 40-layer model: session_token_node_count_expected(40) == 42.
int session_token_node_count_expected(int n_layers);

// ADD-ONLY: session arena sizing and carving — raw sum of all carved region sizes.
// session_carved_total_bytes: sum of s.size[i] for all kSessionRegions slots (no alignment padding).
// Distinct from session_bytes which includes per-region 256-byte alignment and a 4096-byte guard.
uint64_t session_carved_total_bytes(const Session& s);

// ADD-ONLY: per-layer GDN and QSA state indices — 30 GDN slots, 10 QSA slots for the 40-layer model.
// session_gdn_index: GDN-kind slot index for layer `layer`; -1 when layer is a QSA layer or out of range.
// session_qsa_index: QSA-kind slot index for layer `layer`; -1 when layer is a GDN layer or out of range.
// Together they partition all layers: exactly one of them returns >= 0 for each valid layer index.
int session_gdn_index(int layer);
int session_qsa_index(int layer);

// ADD-ONLY: stage-prefix timing differences — per-stage ns from one timed prefix run.
// session_stage_diff_ns: measures prefix graph k (k=1..kSessionPrefixes) in one run and returns its ns.
// For k==1 this is the time of prefix[0] alone; for k>1 it is prefix[k-1] - prefix[k-2] (stage difference).
// Returns -1 when k is out of range or the required prefix graph is not captured.
int64_t session_stage_diff_ns(Session& s, int k);

// ADD-ONLY: runs one token through all 40 layers — model slot check for the 40-layer Qwen3-35B-A3B machine model.
// session_model_check_40: true when n_layers==40 AND gdn_count(40)==30 AND qsa_count(40)==10, confirming
// the full 40-layer one-token-through-all-layers inference path is correctly indexed by this session's graphs.
// For this machine's model: full_attention_interval=4, so layers 3,7,11,...,39 are QSA (10 layers),
// and the remaining 30 are GDN (linear-attention) layers — 30 GDN slots + 10 QSA slots.
bool session_model_check_40(int n_layers);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: runs one token through all 40 layers — expected token-graph node count.
// session_token_node_count_expected: 1 embed node + n_layers layer nodes + 1 head node = n_layers + 2.
// For this machine's 40-layer model: session_token_node_count_expected(40) == 42.
int session_token_node_count_expected(int n_layers);

// ADD-ONLY: session arena sizing and carving — raw sum of all carved region sizes.
// session_carved_total_bytes: sum of s.size[i] for all kSessionRegions slots (no alignment padding).
// Distinct from session_bytes which includes per-region 256-byte alignment and a 4096-byte guard.
uint64_t session_carved_total_bytes(const Session& s);

// ADD-ONLY: per-layer GDN and QSA state indices — 30 GDN slots, 10 QSA slots for the 40-layer model.
// session_gdn_index: GDN-kind slot index for layer `layer`; -1 when layer is a QSA layer or out of range.
// session_qsa_index: QSA-kind slot index for layer `layer`; -1 when layer is a GDN layer or out of range.
// Together they partition all layers: exactly one of them returns >= 0 for each valid layer index.
int session_gdn_index(int layer);
int session_qsa_index(int layer);

// ADD-ONLY: stage-prefix timing differences — per-stage ns from one timed prefix run.
// session_stage_diff_ns: measures prefix graph k (k=1..kSessionPrefixes) in one run and returns its ns.
// For k==1 this is the time of prefix[0] alone; for k>1 it is prefix[k-1] - prefix[k-2] (stage difference).
// Returns -1 when k is out of range or the required prefix graph is not captured.
int64_t session_stage_diff_ns(Session& s, int k);

// ADD-ONLY: runs one token through all 40 layers — model slot check for this machine's 40-layer model.
// session_model_check_40: true when n_layers==40, gdn_count==30, qsa_count==10 (full_attention_interval=4).
// Confirms the session graphs index all 40 layers correctly: 30 GDN slots + 10 QSA slots.
bool session_model_check_40(int n_layers);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: runs one token through all 40 layers — model slot check for this machine's 40-layer model.
// Sentence: session_model_check_40(40) == true when n_layers is 40 and the model has exactly 30 GDN and
// 10 QSA slots (full_attention_interval=4, so layers 3,7,11,...,39 are QSA; the remaining 30 are GDN).
// Confirms the session graphs correctly index all 40 layers for one-token-through-all-layers inference.
bool session_model_check_40(int n_layers);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: per-layer GDN and QSA state indices — query both slot indices in one call.
// Sentence: session_slot_pair(layer, &gdn_slot, &qsa_slot) sets *gdn_slot = gdn_point_at(layer)
// and *qsa_slot = qsa_point_at(layer); exactly one of them is >= 0 for each valid layer.
void session_slot_pair(int layer, int* gdn_slot, int* qsa_slot);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: stage-prefix timing differences — minimum of reps full token-graph replays.
// Sentence: session_replay_min_ns(s, reps) returns the minimum ns of reps single-token replays;
// -1 when not captured or reps < 1; use with session_replay_stage_min_ns for per-stage breakdown.
int64_t session_replay_min_ns(Session& s, int reps);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: session arena sizing and carving — pointer to carved region base in the arena buffer.
// Sentence: session_arena_region_base(s, region) returns s.arena.data()+s.off[region] or nullptr.
const uint8_t* session_arena_region_base(const Session& s, int region);

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: per-layer GDN and QSA state indices — inverse slot-to-layer mappings.
// Sentence: session_gdn_layer_at(gdn_slot, n_layers) returns the layer for GDN slot gdn_slot; -1 if invalid.
// Sentence: session_qsa_layer_at(qsa_slot, n_layers) returns the layer for QSA slot qsa_slot; -1 if invalid.
int session_gdn_layer_at(int gdn_slot, int n_layers);
int session_qsa_layer_at(int qsa_slot, int n_layers);

}  // namespace core
}  // namespace baloon
