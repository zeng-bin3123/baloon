#include "baloon/core_prefill.hpp"
#include "baloon/f16_conversion.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace baloon {
namespace core {
namespace chunked_prefill_port {
// Clock — alias for std::chrono::steady_clock
using Clock = std::chrono::steady_clock;
// C — default chunk size
[[maybe_unused]] constexpr uint64_t C = 512;
// N — layer count
[[maybe_unused]] constexpr uint64_t N = 48;
// DQ — dequant ring slots
[[maybe_unused]] constexpr uint64_t DQ = kPrefillDqRing;
// STAGE — staging ring slots
[[maybe_unused]] constexpr uint64_t STAGE = kPrefillStageRing;
// EPS — epsilon
[[maybe_unused]] constexpr float EPS = 1e-6f;
// GEMM_SCRATCH — 32 MiB default
constexpr uint64_t GEMM_SCRATCH = 32ull << 20;
// GEMM_WS — 16 MiB default
constexpr uint64_t GEMM_WS = 16ull << 20;
// ms_since — elapsed ms
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
// need — assert with message
inline void need(bool cond, const char* what) {
    if (!cond) throw std::runtime_error(std::string("prefill: ") + what);
}
// Alloc — bump allocator
struct Alloc {
    enum Mode { Count, Bump, Owned } mode = Count;
    uint64_t cap = 0, used = 0;
    bool failed = false;
    uint64_t take(uint64_t bytes) {
        const uint64_t r = round_bytes(bytes);
        if (mode == Count) { const uint64_t at = used; used += r; return at; }
        const uint64_t at = used;
        if (used + r > cap) { failed = true; return at; }
        used += r; return at;
    }
};
}  // namespace chunked_prefill_port

// MAXBLOB — max of blob sizes
uint64_t MAXBLOB(const std::vector<uint64_t>& blob_sizes) {
    uint64_t m = 0;
    for (uint64_t b : blob_sizes) m = std::max(m, b);
    return m;
}

// group_experts — counting sort grouping (needed by test)
bool group_experts(const std::vector<uint32_t>& experts, uint32_t n_experts, ExpertGrouping& g) {
    g = ExpertGrouping{};
    if (n_experts == 0) return false;
    std::vector<uint64_t> cnt(n_experts, 0);
    for (uint32_t e : experts) { if (e >= n_experts) return false; ++cnt[e]; }
    g.off.assign((size_t)n_experts + 1, 0);
    for (uint32_t e = 0; e < n_experts; ++e) g.off[e + 1] = g.off[e] + cnt[e];
    std::vector<uint64_t> cur(g.off.begin(), g.off.end() - 1);
    g.row.resize(experts.size());
    for (size_t i = 0; i < experts.size(); ++i) g.row[i] = cur[experts[i]]++;
    uint32_t j = 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!cnt[e]) continue;
        g.order.push_back(e);
        g.stage_slot.push_back((uint32_t)(j % kPrefillStageRing));
        g.dq_slot.push_back((uint32_t)(j % kPrefillDqRing));
        ++j;
    }
    return true;
}

// Prefill::Prefill — constructor
Prefill::Prefill(const PrefillConfig& c) : c_(c) {
    const uint64_t T = c.T;
    if (c_.gemm_scratch == 0) c_.gemm_scratch = chunked_prefill_port::GEMM_SCRATCH;
    if (c_.gemm_ws == 0) c_.gemm_ws = chunked_prefill_port::GEMM_WS;
    seq_ = { T*c.n_embd*4, T*c.hc*c.n_embd*4, T*c.attn_dim*4, T*2*c.kv_dim*4,
             T*(uint64_t)c.n_experts*4, T*(uint64_t)c.top_k*4, T*(uint64_t)c.top_k*4,
             kPrefillStageRing*c.blob_bytes, kPrefillDqRing*c.dq_bytes, c_.gemm_scratch, c_.gemm_ws };
}
// Prefill::~Prefill — destructor
Prefill::~Prefill() = default;
// Prefill::counted_bytes — count-only allocation replay
uint64_t Prefill::counted_bytes() const {
    chunked_prefill_port::Alloc a;
    for (uint64_t b : seq_) a.take(b);
    return a.used;
}
// Prefill::bytes_needed — counted + 8 MiB slack
uint64_t Prefill::bytes_needed() const { return counted_bytes() + kPrefillSlackBytes; }
// Prefill::init — bump or owned allocation
bool Prefill::init(void* region, uint64_t cap) {
    inited_ = false; offs_.clear(); used_ = 0; owned_.clear();
    chunked_prefill_port::Alloc a;
    if (region) { a.mode = chunked_prefill_port::Alloc::Bump; a.cap = cap; }
    else { owned_.assign((size_t)counted_bytes(), 0); a.mode = chunked_prefill_port::Alloc::Owned; a.cap = owned_.size(); }
    for (uint64_t b : seq_) offs_.push_back(a.take(b));
    if (a.failed) { offs_.clear(); owned_.clear(); return false; }
    used_ = a.used; inited_ = true; return true;
}
// Prefill::run — chunk loop with per-layer hooks
bool Prefill::run(uint64_t n_tokens, const PrefillHooks& h, PrefillStats* st) {
    if (c_.T == 0 || c_.n_layers <= 0) return false;
    PrefillStats s;
    for (uint64_t c0 = 0; c0 < n_tokens;) {
        const uint64_t T = std::min<uint64_t>(c_.T, n_tokens - c0);
        for (int l = 0; l < c_.n_layers; ++l) {
            if (h.hc_read) h.hc_read(l, c0, T);
            if (h.mixer) h.mixer(l, c0, T);
            if (h.moe) h.moe(l, c0, T);
            if (h.write) h.write(l, c0, T);
            ++s.layer_calls;
            (l % 4 == 3 ? s.qsa_calls : s.gdn_calls) += 1;
        }
        s.chunk_lens.push_back(T); ++s.chunks; s.tokens += T; c0 += T;
    }
    if (st) *st = s; return true;
}
// bf16_proj — BF16 weight projection
void bf16_proj(const uint16_t* w, const float* x, uint64_t T, uint64_t rows, uint64_t cols, float* out) {
    for (uint64_t t = 0; t < T; ++t)
        for (uint64_t r = 0; r < rows; ++r) {
            double a = 0;
            for (uint64_t j = 0; j < cols; ++j)
                a += (double)f16::bf16_to_float(w[r*cols+j]) * (double)x[t*cols+j];
            out[t*rows+r] = (float)a;
        }
}
// native_proj — float weight projection
void native_proj(const float* w, const float* x, uint64_t T, uint64_t rows, uint64_t cols, float* out) {
    for (uint64_t t = 0; t < T; ++t)
        for (uint64_t r = 0; r < rows; ++r) {
            double a = 0;
            for (uint64_t j = 0; j < cols; ++j)
                a += (double)w[r*cols+j] * (double)x[t*cols+j];
            out[t*rows+r] = (float)a;
        }
}
}  // namespace core
}  // namespace baloon
