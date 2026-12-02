// spec_controller.hpp — speculative-decoding controller for the K_MAX=8 decode window.
// Scope sentences implemented below:
//   S1 draft admission          — choose() scans MTP and lookup candidates, picks k maximising
//                                 expected tokens/ms, falls back to k=0 if gain < threshold.
//   S2 accepted-token accounting — observe() EMA-updates per-position acceptance probabilities
//                                  after each verify round.
//   S3 committed-position tracking — committed(accepted,k) = 1+min(accepted,k);
//                                    keep_draft gates on 5% gain.
#pragma once
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <vector>

namespace baloon {
namespace spec {

// ── S1: draft admission ────────────────────────────────────────────────────────────────────────
// K_MAX: the maximum speculative draft length; equals num_experts_per_tok from the model config.
constexpr uint64_t K_MAX = 8;
static_assert(K_MAX == 8, "K_MAX must equal the model's num_experts_per_tok (8)");

// step_idx: cost-table position for a draft of length k.  n = k+1 clamped to [1, K_MAX+1]; index = n-1.
[[nodiscard]] inline uint64_t step_idx(uint64_t k) {
    return std::max<uint64_t>(1, std::min<uint64_t>(k + 1, K_MAX + 1)) - 1;
}

// bucket: quality tier for a suffix-lookup match of length m.
[[nodiscard]] inline uint64_t bucket(uint64_t m) { return m >= 16 ? 3 : m >= 8 ? 2 : m >= 5 ? 1 : 0; }

// S1 — expected tokens: integer (exact) and floating-point forms.
// tail_nat: sum of cumulative acceptance products over k positions.
template <class P> [[nodiscard]] inline uint64_t tail_nat(P p, uint64_t i, uint64_t k, uint64_t run) {
    uint64_t s = 0;
    for (; k > 0; --k, ++i) { run *= p(i); s += run; }
    return s;
}
template <class P> [[nodiscard]] inline uint64_t expect_nat(P p, uint64_t k) { return 1 + tail_nat(p, 0, k, 1); }

// expected: 1 + sum_{i<k} prod_{j<=i} p[j].  Used by choose() to score each candidate k.
[[nodiscard]] inline double expected(const double* p, uint64_t k) {
    double run = 1.0, s = 1.0;
    for (uint64_t i = 0; i < k; ++i) { run *= p[i]; s += run; }
    return s;
}

// pick_best: return the maximum over {init} ∪ cands (choose() uses this for the scan result).
[[nodiscard]] inline uint64_t pick_best(uint64_t init, const std::vector<uint64_t>& cands) {
    uint64_t b = init;
    for (uint64_t c : cands) b = std::max(b, c);
    return b;
}

// ── S2: accepted-token accounting ─────────────────────────────────────────────────────────────
// seen: number of positions updated by observe() — the accepted prefix plus the first rejected one.
[[nodiscard]] inline uint64_t seen(uint64_t k, uint64_t accepted) {
    return std::min(k, std::min(accepted, k) + 1);
}

// ema_step: one EMA update in fixed-point (denominator S, step e, current value x, new evidence h).
[[nodiscard]] inline uint64_t ema_step(uint64_t S, uint64_t e, uint64_t x, uint64_t h) {
    return ((S - e) * x + e * h) / S;
}

// ── S3: committed-position tracking ───────────────────────────────────────────────────────────
// Cost-table ratios × 100 for a verify pass of n tokens (n = step_idx(k)+1), indexed by n-1.
constexpr uint32_t kDenseRatio[K_MAX + 1]    = {100, 105, 130, 145, 185, 220, 260, 300, 330};
constexpr uint32_t kDistinctRatio[K_MAX + 1] = {100, 170, 231, 288, 340, 389, 435, 480, 520};
static_assert(sizeof(kDenseRatio)    / sizeof(kDenseRatio[0])    == K_MAX + 1, "kDenseRatio must have K_MAX+1 entries");
static_assert(sizeof(kDistinctRatio) / sizeof(kDistinctRatio[0]) == K_MAX + 1, "kDistinctRatio must have K_MAX+1 entries");

// committed: tokens committed by one verify pass = 1 + min(accepted, k).
[[nodiscard]] inline uint64_t committed(uint64_t accepted, uint64_t k) { return 1 + std::min(accepted, k); }

// keep_draft: gate on 5% gain — keep only when best * 100 >= baseline * 105.
[[nodiscard]] inline bool keep_draft(uint64_t best, uint64_t baseline) {
    return (unsigned __int128)baseline * 105 <= (unsigned __int128)best * 100;
}

// ── Types shared by all three sentences ───────────────────────────────────────────────────────
enum class Drafter { None, Mtp, Lookup };
using Source = Drafter;  // Source is an alias: the draft origin (none | MTP head | suffix lookup).

struct CostModel {
    double table[K_MAX + 1];     // verify-pass time for n = step_idx(k)+1 tokens, indexed by step_idx(k)
    double mtp_ms_per_tok = 0.0; // extra cost per MTP-drafted token (S1)
    double lookup_ms = 0.0;      // fixed cost of a lookup proposal (S1)
    CostModel() { for (uint64_t i = 0; i <= K_MAX; ++i) table[i] = 1.0; }
    [[nodiscard]] double step_ms(uint64_t k) const { return table[step_idx(k)]; }
    [[nodiscard]] double step(uint64_t k)    const { return step_ms(k); }
};

struct Choice {
    Drafter drafter = Drafter::None; uint64_t k = 0; double rate = 0.0;
    // S1: drafting() is true iff a drafter was chosen and k > 0.
    [[nodiscard]] bool drafting() const { return drafter != Drafter::None && k > 0; }
};

// ── Controller: implements all three sentences ────────────────────────────────────────────────
class Controller {
public:
    double ema = 0.1;          // S2: EMA learning rate
    double threshold = 0.05;   // S1: required relative gain over plain decoding (5%)
    CostModel cost;
    double mtp_p[K_MAX];       // S2: per-position MTP acceptance probability (learned by observe)
    double lookup_q[4];        // S2: per-bucket lookup acceptance probability (learned by observe)

    Controller() {
        for (uint64_t i = 0; i < K_MAX; ++i) mtp_p[i] = 0.5;
        const double q[4] = {0.3, 0.5, 0.7, 0.85};
        for (int i = 0; i < 4; ++i) lookup_q[i] = q[i];
    }

    // S2: reset_ema — clear learned acceptance probabilities for a new session.
    void reset_ema() {
        for (uint64_t i = 0; i < K_MAX; ++i) mtp_p[i] = 0.5;
        const double q[4] = {0.3, 0.5, 0.7, 0.85};
        for (int i = 0; i < 4; ++i) lookup_q[i] = q[i];
    }

    // S1: expected committed tokens for source src with draft length k.
    [[nodiscard]] double expected(Source src, uint64_t k, uint64_t lookup_match = 0) const {
        if (src == Source::None || k == 0) return 1.0;
        k = std::min(k, K_MAX);
        if (src == Source::Mtp) return spec::expected(mtp_p, k);
        double q[K_MAX];
        for (uint64_t i = 0; i < K_MAX; ++i) q[i] = lookup_q[bucket(lookup_match)];
        return spec::expected(q, k);
    }

    // S1: choose — scan MTP (up to mtp_k_max) and lookup (up to lookup_avail) candidates;
    //             pick k maximising expected_tokens / cost_ms; fall back to k=0 if gain < threshold.
    [[nodiscard]] Choice choose(uint64_t mtp_k_max, uint64_t lookup_avail, uint64_t lookup_match) const {
        const double base = 1.0 / cost.step_ms(0);
        Choice best; best.rate = base;
        const uint64_t mk = std::min(mtp_k_max, K_MAX);
        for (uint64_t k = 1; k <= mk; ++k) {
            const double r = expected(Source::Mtp, k) / (cost.step_ms(k) + (double)k * cost.mtp_ms_per_tok);
            if (r > best.rate) { best.drafter = Source::Mtp; best.k = k; best.rate = r; }
        }
        const uint64_t lk = std::min(lookup_avail, K_MAX);
        for (uint64_t k = 1; k <= lk; ++k) {
            const double r = expected(Source::Lookup, k, lookup_match) / (cost.step_ms(k) + cost.lookup_ms);
            if (r > best.rate) { best.drafter = Source::Lookup; best.k = k; best.rate = r; }
        }
        if (best.drafter == Source::None || best.rate < base * (1.0 + threshold))
            return Choice{Source::None, 0, base};
        return best;
    }

    // S2: observe — EMA-update acceptance probabilities for the seen(k,accepted) positions.
    //              MTP updates mtp_p[i]; lookup updates lookup_q[bucket(match)].
    void observe(Drafter d, uint64_t k, uint64_t accepted, uint64_t lookup_match = 0) {
        if (d == Drafter::None || k == 0) return;
        const uint64_t n = seen(k, accepted);
        for (uint64_t i = 0; i < n; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            if (d == Drafter::Mtp) { if (i < K_MAX) mtp_p[i] += ema * (hit - mtp_p[i]); }
            else { double& q = lookup_q[bucket(lookup_match)]; q += ema * (hit - q); }
        }
    }
};

// ── S3: per-mille (fixed-point × 1000) forms of the theory ───────────────────────────────────
// clamp_n: table index n ∈ [1, K_MAX+1], same as step_idx+1.
[[nodiscard]] inline uint64_t clamp_n(uint64_t k) {
    return std::max<uint64_t>(1, std::min<uint64_t>(k + 1, K_MAX + 1));
}
// exp_aux_pm: sum of cumulative products in per-mille (1000 = 1.0).
template <class P> [[nodiscard]] inline uint64_t exp_aux_pm(P p, uint64_t i, uint64_t run, uint64_t k) {
    uint64_t s = 0;
    for (; k > 0; --k, ++i) { run = run * p(i) / 1000; s += run; }
    return s;
}
// expected_pm: S3 — expected committed tokens per mille (always >= 1000).
template <class P> [[nodiscard]] inline uint64_t expected_pm(P p, uint64_t k) {
    return 1000 + exp_aux_pm(p, 0, 1000, k);
}
// clears_gate_pm: S3 — keep when base*(1000+gain) <= rate*1000, i.e., gain% improvement holds.
[[nodiscard]] inline bool clears_gate_pm(uint64_t rate, uint64_t base, uint64_t gain) {
    return (unsigned __int128)base * (1000 + gain) <= (unsigned __int128)rate * 1000;
}
// lookup_clip: S1 — clip lookup candidate count to the window limit K_MAX.
[[nodiscard]] inline uint64_t lookup_clip(uint64_t avail) { return std::min<uint64_t>(avail, K_MAX); }

}  // namespace spec
}  // namespace baloon
