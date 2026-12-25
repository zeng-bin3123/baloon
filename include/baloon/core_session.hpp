// core_session.hpp - one token through all layers (host model): session arena sizing/carving, per-layer GDN/QSA state
// indexing, stage-prefix timing differences and the doorbell-driven session loop.
// session_bytes = align256(sum of region sizes) + 4096 and session_init carves each region at a 256-byte aligned cursor,
// so the carve fits inside the reported size (<= 16 regions). GDN layers are numbered separately from QSA layers
// (l % 4 == 3 is QSA): 36 GDN states, 12 QSA states. Stage times are differences of consecutive prefix times.
// session_loop expects ring value l+1 from layer l; the dump holds (n_layers+1)*hc*n_embd floats.
#pragma once
#include <atomic>
#include <memory>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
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

// ---- the host stream the session port runs on ---------------------------------------------------------------------------
// The reference enqueues graphs, copies and events on a CUDA stream and polls them from the host.  HostStream is that
// stream on this side: one in-order worker thread, so a launched graph really runs while the host polls the doorbell.
class HostStream {
public:
    HostStream();
    ~HostStream();
    HostStream(const HostStream&) = delete;
    HostStream& operator=(const HostStream&) = delete;
    void enqueue(std::function<void()> f);           // cudaLaunch*/cudaMemcpyAsync
    uint64_t submitted() const { return enq_; }
    bool reached(uint64_t ticket) const { return done_.load(std::memory_order_acquire) >= ticket; }
    bool idle() const { return reached(enq_); }      // cudaStreamQuery == cudaSuccess
    void synchronize();                              // cudaStreamSynchronize
private:
    void run();
    mutable std::mutex m_;
    std::condition_variable cv_, idle_cv_;
    std::deque<std::function<void()>> q_;
    uint64_t enq_ = 0;
    std::atomic<uint64_t> done_{0};
    bool stop_ = false;
    std::thread worker_;
};
// cudaEvent_t: the ticket of the stream position it was recorded at, and the time the stream passed it.
struct HostEvent {
    uint64_t ticket = 0;
    std::shared_ptr<std::atomic<int64_t>> at_ns = std::make_shared<std::atomic<int64_t>>(-1);
};
void event_record(HostEvent& e, HostStream& st);                 // cudaEventRecord
bool event_query(const HostEvent& e, const HostStream& st);      // cudaEventQuery == cudaSuccess
double event_elapsed_ms(const HostEvent& a, const HostEvent& b); // cudaEventElapsedTime
// cudaGraphExec_t: the nodes captured once and replayed in order; a node is one launch.
struct HostGraph { std::vector<std::function<void()>> nodes; };
bool graph_launch(const HostGraph* g, HostStream& st);           // cudaGraphLaunch

struct TokenGraph {
    std::vector<std::function<void()>> nodes;          // legacy model
    bool captured = false;
    // reference fields (session_capture_token / session_run_token)
    HostGraph exec;
    int64_t n_layers = 0;
    const float* y_src = nullptr;    // the pinned host staging the graph's H2D copies read (baked in)
    size_t parts_bytes = 0;
    int64_t calls = 0;
    double ms_wait = 0;              // host waiting for rings
    double ms_pool = 0;              // host inside the pool
    int64_t flushes = 0;             // stream queries made because a ring was slow to appear
    int64_t launches = 0;            // graph launches of the last session_run_token: the whole token is one
};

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
    // reference fields: the pool's answer staging (`parts_bytes` long) and the probe event of the loop
    float* y_miss = nullptr;
    size_t parts_bytes = 0;
    HostEvent probe;
    bool init(uint64_t k_parts, uint64_t n_embd_);
    bool init(size_t parts_bytes_in, std::string& err);
    void free();
    uint64_t bytes() const { return k * n_embd * 4; }
};

constexpr bool spin_boundary(uint64_t spins) { return (spins + 1) % 1024 == 0; }
// Layer l waits for ring value l+1, then consume(l) runs. After each 1024-spin boundary `escalate` is called; if it
// returns false (or max_spins is exhausted) the loop gives up and returns false.
bool session_loop(Doorbell& ring, int n_layers, const std::function<void(int layer)>& consume,
                  uint64_t max_spins = UINT64_MAX, const std::function<bool()>& escalate = nullptr);

}  // namespace core
}  // namespace baloon

#include "baloon/core_session_legacy.hpp"   // the legacy Session model, inline
