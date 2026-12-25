// core_verify.hpp - window verifier (host model): record a draft window, publish per-(layer, group) expert plans in two
// plan slots, raise the monotone progress flag, DMA-fetch experts into bounded staging, accept the longest agreeing prefix
// and commit it. Ring value of step k = layer*G + group is k+1; groups split the T window rows at ceil(T/2).
#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "baloon/core_session_state.hpp"

namespace baloon {
namespace core {

class Verifier {
public:
    struct Config {
        uint64_t max_t = 8, n_layers = 48, groups = 1;       // groups: 1 or 2
        uint64_t plan_cap = 64;                              // router entries per plan slot
        uint64_t staging_cap = 64;                           // expert fetches per window
        uint64_t row_floats = 0;                             // floats of one residual row (hc * n_embd)
    };
    struct Step { uint64_t layer, group, ring, row_begin, row_end; };

    Verifier() = default;
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    ~Verifier();

    bool init(const Config& c);
    bool record_window(const int32_t* tokens, uint64_t T);       // tokens[0] = last committed, then T-1 drafts
    bool capture();                                              // build the (layer, group) schedule
    bool capture_commit();                                       // arm the commit graph
    uint64_t run(const std::function<void(const Step&)>& body);  // execute the schedule, raising the flag per step
    void set_plan_slot(uint64_t group);                          // select the plan slot written by publish_plan
    bool publish_plan(uint64_t layer, uint64_t group, const std::vector<int32_t>& words);
    void raise_flag(uint32_t v);                                 // never lowers the flag
    uint32_t flag() const { return flag_.load(std::memory_order_acquire); }
    bool fetch_dma(const uint8_t* src, uint64_t bytes);          // staging copy; false once the fetch budget is spent
    uint64_t accept_len(const std::vector<int32_t>& greedy) const;      // a: longest prefix with window[a+1] == greedy[a]
    bool commit(uint64_t a, int64_t pos0, std::vector<int32_t>& entries);   // commit vector for a accepted drafts
    float* final_R(uint64_t a);                                  // residual row of the last accepted position

    const std::vector<Step>& schedule() const { return schedule_; }
    const std::vector<int32_t>& plan_slot_words(uint64_t group) const { return plan_[group & 1]; }
    uint64_t T() const { return T_; }
    uint64_t fetches() const { return fetches_; }
    uint64_t staged_bytes() const { return staged_; }
    bool commit_armed() const { return commit_armed_; }

private:
    Config c_;
    bool inited_ = false, commit_armed_ = false;
    uint64_t T_ = 0, slot_ = 0, fetches_ = 0, staged_ = 0;
    std::vector<int32_t> window_;
    std::vector<Step> schedule_;
    std::vector<int32_t> plan_[2];
    std::vector<uint8_t> staging_;
    std::vector<float> R_;
    std::atomic<uint32_t> flag_{0};
};


// ---- port of the reference verify window (src/core/verify.cpp) ----------------------------------------------------------
// The speculative-decode verify window: one arena carved by a two-pass bump allocator, a T-token window recorded once per
// T (optionally split into two token groups that interleave the CPU experts of one with the mixers of the other), a
// per-(layer, group) doorbell the host pool answers, and a commit that keeps only the first n_keep tokens' state.
class NativeHead;
namespace spec_window {

constexpr int kVerifyMaxT = 8;              // the verify kernels' window
constexpr int kCpuMaxT = 8;                 // cpu::MAXT: tokens the CPU expert pool takes at once
constexpr int64_t kStagingBlobs = 16;       // VRAM slots for the PCIe share of the missed experts
// window[0] is the last accepted token, window[1..T-1] the drafts, out[t] the greedy argmax after window[t].  Draft t
// is accepted iff it equals out[t-1] and every earlier draft was; returns n_keep = 1 + accepted drafts (1 <= n_keep <= T),
// so the kept tokens plus the bonus out[n_keep-1] are exactly what greedy decode would have produced.
// The per-(layer, group) flag table: two phases (plan published, PCIe share landed) x up to 64 layers x two groups.
constexpr int kFlagLayers = 64;
constexpr int kFlagSets = 2 * kFlagLayers * 2;
constexpr int flag_index(int phase, int64_t layer, int group) { return (phase * kFlagLayers + (int)layer) * 2 + group; }
// The pool's output for a window is n_tok * k rows of n_embd; the doorbell payload is T * n_embd floats.
constexpr int64_t pool_rows(int64_t n_tok, int64_t k) { return n_tok * k; }
constexpr int64_t payload_floats(int64_t T, int64_t n_embd) { return T * n_embd; }
int accept_greedy(const int32_t* window, const int32_t* out, int T);
// The CPU's work for one layer of a window: the union of the T tokens' missed experts (ids rows of k, res[e] < 0 means
// not VRAM-resident).  Shared misses are computed once, so this is at most T times one token's misses.
int64_t window_union_misses(const int32_t* ids, int T, int64_t k, const int32_t* res_layer, int64_t n_expert);

// The CPU pool for a window: (user, x rows, ids rows, n_tok, k, out rows, layer).
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);
// The VRAM expert tier: per (layer, expert) the slot or -1, slot 0 of the arena, bytes per slot.
struct VerifyHits {
    const int32_t* d_res = nullptr;
    const uint8_t* cache_base = nullptr;
    int64_t blob = 0;
};
// The plan the pool publishes per (layer, group): counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad |
// ptr(cap u64) | ptr2(cap u64) | start2(cap+1).  counts: [GPU-resident entries, hit entries, PCIe entries, -].
struct PlanSink {
    int32_t* counts = nullptr;
    int32_t* start = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
    unsigned long long* ptr = nullptr;
    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    int64_t cap = 0;
    unsigned long long staging = 0;         // this group's staging slots
    int64_t staging_cap = 0;
    int pcie_mode = 0;                      // 2: stage the PCIe share with a copy, then point at staging
    void (*publish)(void* ctx) = nullptr;
    void (*fetch)(void* ctx, const uint8_t* const* src, int n, size_t bytes) = nullptr;
    void* ctx = nullptr;
};
// The u64 region starts at an even int32 offset; the block is that offset + 2*cap*2 (ptr, ptr2) + start2 + 1.
constexpr int64_t plan_ptr_off(int64_t cap) { return ((4 + (cap + 1) + cap + cap) + 1) & ~1ll; }
constexpr int64_t plan_i32(int64_t cap) { return plan_ptr_off(cap) + 4 * cap + (cap + 1) + 1; }

// What one (layer, group) of the window hands the layer's kernels: tokens [tb, te) of a T-token window.
struct WindowCtx {
    int64_t layer = 0;
    int group = 0, tb = 0, te = 0, T = 0;
    int64_t pos0 = 0;
    const int32_t* tokens = nullptr;        // device copy of the window's tokens
    float* R = nullptr;                     // T rows of hc * n_embd: the window's residual
    float* x = nullptr;                     // T rows of n_embd: the routed activation (doorbell payload)
    int32_t* ids = nullptr;                 // T rows of k
    float* w = nullptr;                     // T rows of k
    const float* parts = nullptr;           // post: T * k rows of n_embd, the experts' answers
    float* hit_out = nullptr;               // T * k rows of n_embd: the resident / staged experts' answers
    const int32_t* dst = nullptr;           // the plan's entries: row (t * k + j) each planned expert answers
    const int32_t* tok = nullptr;
    float eps = 0;
};
// One layer's commit: replay the first n_keep tokens (commit vector) into the layer's recurrent / indexer state.
struct CommitCtx {
    int64_t layer = 0, gdn_index = -1, qsa_index = -1;
    const int32_t* commit = nullptr;        // [n_keep, n_keep-1, pos0+t or -1 ...]
    int max_t = 0;
    float* gdn_state = nullptr;
    QsaState* qsa = nullptr;
    float eps = 0;
};
// The layer weights and kernels as the window sees them (the reference passes a WeightTable).
struct VerifyTables {
    std::function<const WeightRef*(int64_t layer, const std::string& name)> weight;   // layer -1: model tensors
    std::function<void(const WindowCtx&)> pre;                    // mixer + router: fills x, ids, w for [tb, te)
    std::function<void(const WindowCtx&, int t)> ple;             // the PLE step of token t (its history advances)
    std::function<void(const WindowCtx&, int64_t entry, const uint8_t* blob)> hit;   // one planned expert -> hit_out
    std::function<void(const WindowCtx&)> post;                   // combine parts with the layer's weights into R
    std::function<int32_t(const float* R_row, int t)> head;       // argmax of token t
    std::function<void(const CommitCtx&)> commit;
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    bool init(const VerifyTables& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    bool commit(int n_keep, std::string& err);
    // Where the next window starts: p0 + n_keep.  Rejected K/V cells (positions >= that) are rewritten by it first.
    int64_t next_pos0() const { return last_pos0_ + last_keep_; }
    const float* final_R(int t) const;
    const float* final_R_all() const { return R_; }
    PlanSink* plan_sink() { return &sink_; }
    void set_split(bool on) { split_ = on; }
    // 0: DMA into staging, 1: the kernels read mapped host memory, 2: a copy kernel stages it.  Anything else is refused.
    bool set_pcie_mode(int mode) {
        if (mode < 0 || mode > 2) return false;
        sink_.pcie_mode = mode;
        return true;
    }
    uint64_t arena_bytes() const { return arena_.size(); }
    int groups(int T) const { return (T >= 0 && T <= kVerifyMaxT) ? groups_[T] : 0; }
    const std::vector<std::string>& order(int T) const { return order_[T]; }   // the recorded stream order
    uint32_t flag_set(int phase, int64_t layer, int group) const { return flag_sets_[flag_index(phase, layer, group)]; }
    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    static void raise_flag(std::atomic<uint32_t>* flag, uint32_t value);

private:
    bool capture(int T, std::string& err);
    bool capture_commit(std::string& err);
    bool record_window(int T, HostGraph& out, std::string& err);
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);

    const VerifyTables* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0, last_t_ = 0;
    int64_t last_pos0_ = 0;
    int last_keep_ = 0;
    int32_t last_tokens_[kVerifyMaxT] = {};
    std::unique_ptr<HostStream> cs_, copy_;
    HostGraph exec_[kVerifyMaxT + 1];
    bool captured_[kVerifyMaxT + 1] = {};
    std::vector<std::string> order_[kVerifyMaxT + 1];
    HostGraph commit_exec_;
    bool commit_captured_ = false;
    // mapped staging (host side == device side here)
    std::vector<std::vector<uint8_t>> mapped_blocks_;
    int32_t *h_tok_ = nullptr, *h_step_ = nullptr, *h_pos_ = nullptr, *h_commit_ = nullptr, *h_out_ = nullptr;
    float *h_ple_ = nullptr, *h_x_ = nullptr, *h_w_ = nullptr, *h_ymiss_ = nullptr;
    int32_t* h_ids_ = nullptr;
    std::atomic<uint32_t> seq_{0}, flag_{0}, flagA_{0}, flagB_{0};
    uint32_t flag_sets_[kFlagSets] = {};      // the window number that last served each (phase, layer, group)
    int cur_grp_ = 0;
    int32_t* h_plan_ = nullptr;
    int64_t plan_i32_ = 0;
    PlanSink sink_;
    uint32_t cur_layer_ = 0;
    bool split_ = false;
    int groups_[kVerifyMaxT + 1] = {};
    // the device arena, carved twice by Bump
    std::vector<uint8_t> arena_;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr, *ids_ = nullptr, *plan_ = nullptr;
    float *ple_ = nullptr, *R_ = nullptr, *x_ = nullptr, *w_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    uint8_t* staging_ = nullptr;
    float* hist_snap_ = nullptr;            // T snapshots of the PLE history, one per token
    int64_t cap_ = 0;
};

}  // namespace spec_window
}  // namespace core
}  // namespace baloon

#include "baloon/core_verify_legacy.hpp"   // the legacy Verifier, inline
