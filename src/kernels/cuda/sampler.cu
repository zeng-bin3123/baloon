// sampler.cu - GPU token sampler: repeat / presence / frequency penalties over the tail history window, greedy argmax
// (ties -> lowest index), and top-k / top-p / temperature sampling with a Philox4x32-10 uniform.
// One CUDA block per row. The (value, index) combine is the shuffle-reduction rule of the router: the challenger wins
// iff larger, or equal with a smaller index; it is commutative and associative, so any tree gives the same winner.
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "baloon/kern_cuda_misc.hpp"

namespace baloon {
namespace kern {

namespace {

constexpr int SAMPLER_THREADS = 256;
constexpr int GREEDY_THREADS = 1024;   // 32 segments of 32 lanes
constexpr int SAMPLED_THREADS = 64;    // sampled path: one thread per token

struct Cand { float v; int i; };
__device__ __forceinline__ Cand comb(Cand a, Cand b) {
    return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

// Occurrences of `tok` in the history window [start, len) of one row.
__device__ __forceinline__ int history_count(const int32_t* hist, int start, int len, int tok) {
    int c = 0;
    for (int k = start; k < len; ++k) c += (hist[k] == tok);
    return c;
}

// repeat penalty (multiply non-positive logits, divide positive ones) when the token occurred, then the
// frequency term count * f and the presence term (a boolean, not the count) are subtracted.
__device__ __forceinline__ float apply_penalties(float l, int count, float repeat, float presence, float freq) {
    if (count > 0) l = l <= 0.f ? l * repeat : l / repeat;
    return l - ((float)count * freq + (count > 0 ? presence : 0.f));
}

// ---- Philox4x32-10 -------------------------------------------------------------------------------------------------
__device__ __forceinline__ void philox4x32_round(uint32_t c[4], const uint32_t k[2]) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c[0]), lo0 = 0xD2511F53u * c[0];
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c[2]), lo1 = 0xCD9E8D57u * c[2];
    const uint32_t n0 = hi1 ^ c[1] ^ k[0], n2 = hi0 ^ c[3] ^ k[1];
    c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
}
// Uniform in [0, 1): the 24-bit mantissa draw (c0 >> 8) * 2^-24, which is < 2^24 so u never rounds to 1.0.
// The 64-bit counter is split into the two 32-bit Philox words (and recovered from them); token t of a batch draws with
// counter + t, so different tokens use different counters.
__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c[4] = {(uint32_t)counter, (uint32_t)(counter >> 32), 0u, 0u};
    uint32_t k[2] = {(uint32_t)seed, (uint32_t)(seed >> 32)};
    for (int r = 0; r < 10; ++r) {
        philox4x32_round(c, k);
        k[0] += 0x9E3779B9u;
        k[1] += 0xBB67AE85u;
    }
    return (float)(c[0] >> 8) * (1.0f / 16777216.0f);
}

// Penalized copy of the row's logits into ws (NaN becomes -inf).
__device__ __forceinline__ void penalize_row(const float* __restrict__ logits, float* __restrict__ ws, int n_vocab, const int32_t* hist, int hstart, int hlen,
                                             float repeat, float presence, float freq) {
    const bool pen = hlen > hstart && (repeat != 1.f || presence != 0.f || freq != 0.f);
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        float l = logits[i];
        if (!(l == l)) l = -INFINITY;
        if (pen) l = apply_penalties(l, history_count(hist, hstart, hlen, i), repeat, presence, freq);
        ws[i] = l;
    }
}

// Block-wide argmax of ws (ties -> lowest index). All threads get the winner.
__device__ __forceinline__ Cand block_argmax(const float* ws, int n_vocab, Cand* sh) {
    Cand best{-INFINITY, n_vocab};
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) best = comb(best, Cand{ws[i], i});
    sh[threadIdx.x] = best;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = comb(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const Cand r = sh[0];
    __syncthreads();
    return r;
}

// Greedy: one block of GREEDY_THREADS = 1024 per token; thread tid scans v = tid + 1024*m (every token once). The
// (value, lower index) step reduces each 32-lane segment by xor shuffles (offsets 16..1 stay inside a segment, so the
// result does not depend on the wave width), the 32 segment partials go to sv[32]/si[32] and one final segment reduces
// them. n_vocab is the "no candidate" index (it loses any tie to a real index); the output falls back to token 0.
__device__ __forceinline__ Cand seg_argmax(Cand c) {
    for (int o = 16; o >= 1; o >>= 1) {
        Cand x;
        x.v = __shfl_xor_sync(0xFFFFFFFFu, c.v, o, 32);
        x.i = __shfl_xor_sync(0xFFFFFFFFu, c.i, o, 32);
        c = comb(c, x);
    }
    return c;
}

__global__ void __launch_bounds__(GREEDY_THREADS)
sampler_greedy_kernel(const float* __restrict__ logits, float* __restrict__ ws, int n_vocab, const int32_t* history, int hist_stride,
                      const int32_t* hist_len, int last_n, float repeat, float presence, float freq, int32_t* __restrict__ out) {
    __shared__ float sv[GREEDY_THREADS / 32];
    __shared__ int si[GREEDY_THREADS / 32];
    const int row = blockIdx.x;
    const float* lg = logits + (size_t)row * n_vocab;
    float* w = ws + (size_t)row * n_vocab;
    const int len = hist_len ? hist_len[row] : 0;
    const int hl = last_n > 0 ? (len < last_n ? len : last_n) : 0;
    penalize_row(lg, w, n_vocab, history ? history + (size_t)row * hist_stride : nullptr, len - hl, len, repeat, presence, freq);
    __syncthreads();
    Cand best{-INFINITY, n_vocab};
    for (int v = threadIdx.x; v < n_vocab; v += GREEDY_THREADS) best = comb(best, Cand{w[v], v});   // greedyElem
    best = seg_argmax(best);
    const int seg = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { sv[seg] = best.v; si[seg] = best.i; }
    __syncthreads();
    if (seg == 0) {
        Cand c = lane < GREEDY_THREADS / 32 ? Cand{sv[lane], si[lane]} : Cand{-INFINITY, n_vocab};
        c = seg_argmax(c);
        if (lane == 0) out[row] = c.i < n_vocab ? c.i : 0;   // every candidate -inf: token 0
    }
}

// Chain order per theory SamplerChain: top_k → top_p → temperature → penalties → pick.
// Survivors chosen on RAW logits; top_p cut on raw-logit probabilities; temperature scales
// the cut survivors; penalties see the SCALED value (penalty_after_temperature_differs).
__global__ void sampler_kernel(const float* __restrict__ logits, float* __restrict__ ws, int n_rows, int n_vocab, const int32_t* history,
                               int hist_stride, const int32_t* hist_len, int last_n, float repeat, float presence, float freq,
                               float temperature, int top_k, float top_p, int min_keep, uint64_t seed, uint64_t counter,
                               int32_t* __restrict__ out) {
    // One thread per token: (n_tokens + 63) / 64 blocks of SAMPLED_THREADS = 64.
    const int row = blockIdx.x * SAMPLED_THREADS + threadIdx.x;
    if (row >= n_rows) return;
    const float* lg = logits + (size_t)row * n_vocab;
    float* w = ws + (size_t)row * n_vocab;
    // Step 1: copy raw logits to ws — NaN becomes -inf, NO penalties here.
    for (int i = 0; i < n_vocab; ++i) { float l = lg[i]; if (!(l == l)) l = -INFINITY; w[i] = l; }
    // Step 2 (top_k): k = top_k > 0 ? min(top_k, KMAX) : 0 (clampK; k never exceeds keep_ids[64]).
    const int kk = top_k > 0 ? (top_k < kSamplerMaxKeep ? top_k : kSamplerMaxKeep) : 0;
    int keep_ids[kSamplerMaxKeep];
    float keep_logit[kSamplerMaxKeep];
    int nk = 0;
    for (int j = 0; j < kk; ++j) {
        // Selection pass: serial scan over ascending v with `if (s > bv)` (scanStep == the reduction step, ties to the
        // lowest index); taken entries were set to -inf and never win again, so every pass picks a new index.
        float bv = -INFINITY;
        int bi = n_vocab;
        for (int v = 0; v < n_vocab; ++v) { const float s = w[v]; if (s > bv) { bv = s; bi = v; } }
        if (bi >= n_vocab) break;
        keep_ids[j] = bi; keep_logit[j] = bv; nk = j + 1;
        w[bi] = -INFINITY;   // taken
    }
    if (nk == 0) { out[row] = 0; return; }
    // Step 3 (top_p): cut on raw-logit probabilities (temperature = 1 for the softmax).
    float wt[kSamplerMaxKeep];
    float z = 0.f;
    for (int j = 0; j < nk; ++j) { wt[j] = expf(keep_logit[j] - keep_logit[0]); z += wt[j]; }
    int cut = nk;
    if (top_p < 1.f) {
        float cum = 0.f;
        for (int j = 0; j < nk; ++j) { cum += wt[j] / z; if (cum >= top_p) { cut = j + 1; break; } }
    }
    if (cut < min_keep) cut = min_keep < nk ? min_keep : nk;   // keepAfterTopP clamp
    if (cut < 1) cut = 1;
    // Step 4 (temperature) + Step 5 (penalties): scale by temperature, then penalise.
    const int len = hist_len ? hist_len[row] : 0;
    const int hl = last_n > 0 ? (len < last_n ? len : last_n) : 0;
    const int32_t* hist = history ? history + (size_t)row * hist_stride : nullptr;
    const bool pen = hl > 0 && (repeat != 1.f || presence != 0.f || freq != 0.f);
    float pl[kSamplerMaxKeep];
    float mx = -INFINITY;
    for (int j = 0; j < cut; ++j) {
        float sl = keep_logit[j] / temperature;             // temperature-scaled logit
        if (pen) sl = apply_penalties(sl, history_count(hist, len - hl, len, keep_ids[j]), repeat, presence, freq);
        pl[j] = sl;
        mx = fmaxf(mx, sl);
    }
    // Step 6 (pick): softmax over penalised logits, Philox uniform draw.
    float zc = 0.f;
    for (int j = 0; j < cut; ++j) { wt[j] = expf(pl[j] - mx); zc += wt[j]; }
    const float target = philox_uniform(seed, counter + (uint64_t)row) * zc;
    float cum = 0.f;
    int pick = cut - 1;
    for (int j = 0; j < cut; ++j) { cum += wt[j]; if (cum > target) { pick = j; break; } }
    out[row] = keep_ids[pick];
}

}  // namespace

cudaError_t sample_tokens(const float* logits, int n_rows, int n_vocab, const int32_t* history, int hist_stride, const int32_t* hist_len,
                          const SamplerParams& p, uint64_t seed, uint64_t counter, float* workspace, int32_t* out_tokens, cudaStream_t stream) {
    if (logits == nullptr || workspace == nullptr || out_tokens == nullptr || n_rows <= 0 || n_vocab <= 0) return cudaErrorInvalidValue;
    if (p.repeat_penalty <= 0.f) return cudaErrorInvalidValue;
    // A non-zero penalty_last_n without a usable history is refused before launch: the refusal fires exactly when
    // penalties are requested (last_n != 0 and a non-neutral repeat/presence/frequency term) without a history.
    {
        const bool penalties = p.last_n != 0 &&
                               (p.repeat_penalty != 1.f || p.presence_penalty != 0.f || p.frequency_penalty != 0.f);
        const bool usable = history != nullptr && hist_len != nullptr && hist_stride > 0;
        if (penalties && !usable) return cudaErrorInvalidValue;
    }
    if (p.temperature <= 0.f) {
        sampler_greedy_kernel<<<n_rows, GREEDY_THREADS, 0, stream>>>(logits, workspace, n_vocab, history, hist_stride, hist_len, p.last_n,
                                                                      p.repeat_penalty, p.presence_penalty, p.frequency_penalty, out_tokens);
    } else {
        // Sampled path: k = top_k > 0 ? min(top_k, KMAX) : 0 with KMAX = 64; k = 0 is the refused case (needs 1..64).
        if (p.top_k <= 0) return cudaErrorInvalidValue;
        sampler_kernel<<<(n_rows + SAMPLED_THREADS - 1) / SAMPLED_THREADS, SAMPLED_THREADS, 0, stream>>>(
            logits, workspace, n_rows, n_vocab, history, hist_stride, hist_len, p.last_n, p.repeat_penalty, p.presence_penalty,
            p.frequency_penalty, p.temperature, p.top_k, p.top_p, p.min_keep, seed, counter, out_tokens);
    }
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon

// Greedy = argmax over penalised RAW logits, lowest index on ties; temperature must NOT be
// applied (temperature-0 bug: inv_t=0 zeros all logits → always picks token 0).

// Chain order: survivors chosen on raw logits (top_k → top_p), then temperature scales them;
// penalties see the scaled value — penalising before scaling yields a different distribution.

// History window is the TAIL min(penalty_last_n, history_len) entries of the history row.
// window_tail theorem: start = len - hlen ≥ 0, end = len, length = hlen.

// philox_uniform: (c0 >> 8) * 2^-24 ∈ [0,1); the 24-bit mantissa is < 2^24 (mantissa24_lt),
// so u is strictly less than 1; inverse-CDF pick never sees u=1.

// philox4x32_round: each of the 10 rounds applies the Philox bijection and advances
// the key by constants 0x9E3779B9 and 0xBB67AE85 (Weyl sequence). After 10 rounds
// the counter is statistically indistinguishable from uniform.
