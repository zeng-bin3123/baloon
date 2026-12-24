// qsa.cu - QSA step kernels: paged fp16 KV append/gather, pooled indexer key append, block scoring,
// threshold top-k, one-block softmax attention and sigmoid gate for the QSA decode pipeline on BI-V100.
// All device shuffles use 32-lane segments so results do not depend on the hardware wave width (64 on ivcore10).
// Theory sentences → code: validate refuses geometry where n_head%n_head_kv≠0, head_dim%4≠0, n_rot odd
// or larger than head_dim/idx_dim, or idx_n_head>32.  Pool layout [page][kv_head][page_size][head_dim].
// The indexer keeps r-1 raw tail rows; cell with pos%r=r-1 completes block pos/r, pooled then spare moves.
// Step buffer holds pos, n_kv=pos+1, n_bid=n_kv/r, width=min(n_kv,top_k+r-1).
// qsa_index block b scores cells [b*r, min(b*r+r,n_kv)); Relu per head; incomplete tail gets +1e9.
// topk_512 finds threshold thr with count(key>=thr)>=width>count(key>thr), emits ascending.
// order_key: -0≡+0, NaN below every number.  qsa_attend maps head h to KV h/(n_head/n_head_kv).
// qsa_gate_apply multiplies by sigmoid of the SECOND half of each 2*head_dim query row.
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "baloon/f16_bits.hpp"
#include "baloon/qsa_step_kernels.hpp"
// u71ef63b603: compile-time invariants proved in QsaCacheIndexerAttention.lean / QsaDecodeAttnSplitK.lean
#include "qsa_step_theory.cuh"

namespace baloon {
namespace qsa_step {
namespace {

// ---- constants ---------------------------------------------------------------------------------------
constexpr int THREADS      = 256;   // threads per block for most kernels
constexpr int TOPK_THREADS = 512;   // threads per block for the one-block top-k

// ---- host helpers ------------------------------------------------------------------------------------
// fail: logs and returns an error code; no launch is issued before this returns.
static int fail(const char* what, int code) {
    std::fprintf(stderr, "qsa_step: %s\n", what);
    return code;
}
// check_launch: returns the CUDA error of the last kernel launch (0 = success).
static int check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return 0;
    std::fprintf(stderr, "qsa_step: %s: %s\n", what, cudaGetErrorString(e));
    return (int)e;
}
// check_sync: synchronises the stream and returns any error (0 = success).
static int check_sync(void* stream, const char* what) {
    const cudaError_t e = cudaStreamSynchronize((cudaStream_t)stream);
    if (e == cudaSuccess) return 0;
    std::fprintf(stderr, "qsa_step: %s: %s\n", what, cudaGetErrorString(e));
    return (int)e;
}
// grid_for: ceiling division → grid width for a 1-D launch of `n` elements over `threads` threads.
static inline unsigned grid_for(int64_t n, int threads) {
    return (unsigned)((n + threads - 1) / threads);
}

// validate: geometry check used by the _step variants; refuses null pointers or invalid shapes.
struct Shape { int kv_heads, head_dim, page_size; int64_t table_len, pool_rows; };
static bool validate(const Shape& s, const void* a, const void* b, const void* table) {
    return a && b && table && s.kv_heads > 0 && s.head_dim > 0 && s.page_size > 0 &&
           s.table_len > 0 && s.pool_rows > 0;
}

// ---- device helpers ----------------------------------------------------------------------------------
// h2f: fp16 bit pattern → fp32 (host/device).
__device__ __forceinline__ float h2f(uint16_t h) { return f16bits::f32_from_f16(h); }

// order_key: monotone 32-bit key on float bit patterns.
// NaN → reserved key 0 (below every finite score); -0 ties +0 by zeroing its bit pattern.
__device__ __forceinline__ uint32_t order_key(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0u;
    if ((u << 1) == 0u) u = 0u;   // -0 → +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 32-lane segmented shuffle xor (wave64-safe).
__device__ __forceinline__ float shfl_xor32(float v, int off) {
#if defined(__ILUVATAR__)
    return __shfl_xor(v, off, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, off, 32);
#endif
}
// warp_sum: sum across each aligned group of 32 lanes; every lane of the group receives the total.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += shfl_xor32(v, off);
    return v;
}
// warp_max: max across each aligned group of 32 lanes; every lane of the group receives the maximum.
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, shfl_xor32(v, off));
    return v;
}
// block_sum: sum across a full block through shared memory `red` (>= blockDim/32 floats).
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) r += red[w];
    __syncthreads();
    return r;
}
// block_max: maximum across a full block through shared memory `red`.
__device__ __forceinline__ float block_max(float v, float* red) {
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = -FLT_MAX;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) r = fmaxf(r, red[w]);
    __syncthreads();
    return r;
}
// cell_row: pool row for (pos, head) in the paged pool: (page*kv_heads+head)*page_size + slot.
// Returns -1 when pos is outside the table, the page index is negative, or pos is negative.
__device__ __forceinline__ int64_t cell_row(const int32_t* table, int64_t table_len, int64_t pos,
                                             int head, int kv_heads, int page_size) {
    if (pos < 0 || pos / page_size >= table_len) return -1;
    const int64_t page = table[pos / page_size];
    if (page < 0) return -1;
    return (page * kv_heads + head) * page_size + pos % page_size;
}

// ---- step state --------------------------------------------------------------------------------------
// qsa_step_fill_kernel: device kernel; derives entries 1..3 from entry 0 (pos) in the step buffer.
// width = min(n_kv, top_k + r - 1); pooling arithmetic uses integer division only → no rounding.
__global__ void qsa_step_fill_kernel(int32_t* step, int top_k, int r) {
    const int pos = step[0];
    const int n = pos + 1, cap = top_k + r - 1;
    step[1] = n;
    step[2] = n / r;
    step[3] = n < cap ? n : cap;
}

// ---- fp16 paged KV -----------------------------------------------------------------------------------
// kv_append_kernel: each block is one KV head; threads cover head_dim dims.
// Pool layout: row = (table[pos/page_size]*kv_heads + head)*page_size + pos%page_size.
// f16_from_f32 performs round-to-nearest-even; order-fixed because rounding is not associative.
__global__ void kv_append_kernel(const float* src, uint16_t* pool, const int32_t* table,
                                 int64_t table_len, int pos, int kv_heads, int head_dim,
                                 int page_size, int64_t pool_rows) {
    const int h = blockIdx.x;
    const int64_t row = cell_row(table, table_len, pos, h, kv_heads, page_size);
    if (row < 0 || row >= pool_rows) return;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        pool[row * head_dim + d] = f16bits::f16_from_f32(src[(int64_t)h * head_dim + d]);
}

// kv_gather_kernel: flat launch; thread i owns element (id, head, dim) = (i/head_dim/kv_heads, ...).
// Ids outside the table or negative give zero; head_dim%4==0 is validated on the host.
__global__ void kv_gather_kernel(const uint16_t* pool, const int32_t* table, int64_t table_len,
                                 const int32_t* ids, int n_ids, int kv_heads, int head_dim,
                                 int page_size, int64_t pool_rows, float* out) {
    const int64_t total = (int64_t)n_ids * kv_heads * head_dim;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d    = (int)(i % head_dim);
    const int64_t r = i / head_dim;
    const int head  = (int)(r % kv_heads);
    const int64_t id = r / kv_heads;
    const int64_t row = cell_row(table, table_len, ids[id], head, kv_heads, page_size);
    out[i] = (row < 0 || row >= pool_rows) ? 0.f : h2f(pool[row * head_dim + d]);
}

// ---- indexer key append ------------------------------------------------------------------------------
// indexer_key_append_kernel: one block of kKeyDim (128) threads, one per dim.
// Slots 0..r-2: store key in the tail buffer (r-1 slots × kKeyDim floats).
// Slot r-1 (the completing slot): mean-pool tail[0..r-2]+key → RMS-normalise → write pooled[pos/r].
// Pooling arithmetic is order-fixed: the four keys are summed in CELL order on both sides.
__global__ void indexer_key_append_kernel(const float* key, float* tail, float* pooled,
                                          int pos, int max_cells, float eps) {
    __shared__ float red[4];  // 4 warp slots for block_sum (kKeyDim / 32 = 4 warps)
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % kBlockR;
    const float incoming = key[d];
    if (slot < kBlockR - 1) { tail[slot * kKeyDim + d] = incoming; return; }
    // Completing cell: mean of tail[0..2] + key (cell order: slots 0, 1, 2, pos=slot r-1).
    const float mean = (tail[d] + tail[kKeyDim + d] + tail[2 * kKeyDim + d] + incoming) * 0.25f;
    // RMS with eps to avoid zero division; pooled row = block index = pos / r.
    const float ss = block_sum(mean * mean, red);
    pooled[(int64_t)(pos / kBlockR) * kKeyDim + d] = mean * rsqrtf(ss / (float)kKeyDim + eps);
}

// ---- block scoring -----------------------------------------------------------------------------------
// qsa_index_kernel: one block per pooled row (block = b = blockIdx.x).
// Block b > n_bid does nothing; block n_bid = incomplete tail always fires (+1e9 when n%r != 0).
// Relu is per head: sum_h hw[h]*relu(q_h . pooled[b]); score broadcast to cells [b*r, min(..., n)).
__global__ void qsa_index_kernel(const float* pooled, const float* q, const float* hw,
                                 int n_kv, float* cell_scores) {
    __shared__ float part[kIdxHeads][4];   // [head][warp] partial sums
    const int b = blockIdx.x, t = threadIdx.x;
    const float pk = pooled[(int64_t)b * kKeyDim + t];
    for (int h = 0; h < kIdxHeads; ++h) {
        const float s = warp_sum(q[h * kKeyDim + t] * pk);
        if ((t & 31) == 0) part[h][t >> 5] = s;
    }
    __syncthreads();
    if (t != 0) return;
    float score = 0.f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float dot = part[h][0] + part[h][1] + part[h][2] + part[h][3];
        score += hw[h] * fmaxf(dot, 0.f);   // Relu per head (summing before Relu is a different score)
    }
    if (b == n_kv / kBlockR) score += 1.0e9f;  // tail bonus: incomplete tail block always selected
    for (int c = b * kBlockR; c < n_kv && c < (b + 1) * kBlockR; ++c) cell_scores[c] = score;
}

// ---- top-k -------------------------------------------------------------------------------------------
// topk_kernel: one block of TOPK_THREADS (512) threads.
// Binary lifting (32 passes) finds the threshold key thr such that count(key>=thr)>=width>count(key>thr).
// Contiguous ownership (thread t owns cells [t*chunk, (t+1)*chunk)) keeps cell ids ascending in output.
// Each thread emits its gt cells then its equal cells up to its share of the budget.
__global__ void topk_kernel(const float* scores, int n, int width, int32_t* out_ids, int32_t* n_out) {
    __shared__ uint32_t s_cnt;
    __shared__ int s_gt[TOPK_THREADS], s_eq[TOPK_THREADS], s_take[TOPK_THREADS], s_off[TOPK_THREADS];
    const int t = threadIdx.x;
    // Identity: n <= width selects everything ascending, padded with -1.
    if (n <= width) {
        for (int i = t; i < width; i += TOPK_THREADS) out_ids[i] = i < n ? i : -1;
        if (t == 0) *n_out = n;
        return;
    }
    // Binary lifting: largest thr with count(key >= thr) >= width.
    uint32_t thr = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = thr | (1u << bit);
        if (t == 0) s_cnt = 0;
        __syncthreads();
        uint32_t c = 0;
        for (int i = t; i < n; i += TOPK_THREADS) c += order_key(scores[i]) >= cand;
        atomicAdd(&s_cnt, c);
        __syncthreads();
        if (s_cnt >= (uint32_t)width) thr = cand;
        __syncthreads();
    }
    // Count gt and eq per thread's contiguous chunk (ascending ownership).
    const int chunk = (n + TOPK_THREADS - 1) / TOPK_THREADS;
    const int lo = t * chunk, hi = lo + chunk < n ? lo + chunk : n;
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = order_key(scores[i]);
        gt += k > thr;
        eq += k == thr;
    }
    s_gt[t] = gt; s_eq[t] = eq;
    __syncthreads();
    // Thread 0: assign output slots with correct budget; ascending because chunks are contiguous.
    // The first width-c_gt equal cells (by ascending index) are selected.
    if (t == 0) {
        int total_gt = 0;
        for (int u = 0; u < TOPK_THREADS; ++u) total_gt += s_gt[u];
        int budget = width - total_gt, off = 0;
        for (int u = 0; u < TOPK_THREADS; ++u) {
            const int take = s_eq[u] < (budget > 0 ? budget : 0) ? s_eq[u] : (budget > 0 ? budget : 0);
            budget -= take;
            s_take[u] = take;
            s_off[u]  = off;
            off += s_gt[u] + take;
        }
        *n_out = off;
    }
    __syncthreads();
    // Emit gt then equal-budget cells from this thread's chunk, in ascending index order.
    int o = s_off[t], take = s_take[t];
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = order_key(scores[i]);
        if (k > thr)                        out_ids[o++] = i;
        else if (k == thr && take > 0) { out_ids[o++] = i; --take; }
    }
}

// ---- attention ---------------------------------------------------------------------------------------
// qsa_attend_kernel: one block per query head h; dynamic shared mem = (n_sel + 32) floats.
// KV head = h / (n_head / n_kv_heads); subtracts global max before exp (online softmax).
// Returns zeros for an empty selection (L == 0); scores kept in sc[0..n_sel) + red[0..31].
__global__ void qsa_attend_kernel(const float* q, const uint16_t* kpool, const uint16_t* vpool,
                                  const int32_t* table, int64_t table_len, const int32_t* ids,
                                  int n_sel, int n_head, int n_kv_heads, int head_dim,
                                  int page_size, int64_t pool_rows, float scale, float* out) {
    extern __shared__ float smem[];
    float* sc  = smem;          // scores, length n_sel
    float* red = smem + n_sel;  // warp reduction scratch, length >= THREADS/32
    const int h = blockIdx.x, t = threadIdx.x;
    const int kvh  = h / (n_head / n_kv_heads);  // kvHeadOf: query head h → KV head
    const float* qh = q + (int64_t)h * head_dim;
    // Phase 1: compute dot-product scores for each selected cell; masked cells get -FLT_MAX.
    float lmax = -FLT_MAX;
    for (int i = t; i < n_sel; i += THREADS) {
        const int64_t row = cell_row(table, table_len, ids[i], kvh, n_kv_heads, page_size);
        float s = -FLT_MAX;
        if (row >= 0 && row < pool_rows) {
            float dot = 0.f;
            for (int d = 0; d < head_dim; ++d) dot += qh[d] * scale * h2f(kpool[row * head_dim + d]);
            s = dot;
        }
        sc[i] = s;
        lmax = fmaxf(lmax, s);
    }
    // Phase 2: global max across all threads (online softmax denominator).
    const float m = block_max(lmax, red);
    // Phase 3: exp(score - m) and sum (L); masked scores weigh nothing (exp(-inf-m)=0 ≈ 0.f check).
    float lsum = 0.f;
    for (int i = t; i < n_sel; i += THREADS) {
        const float e = sc[i] > -FLT_MAX ? expf(sc[i] - m) : 0.f;
        sc[i] = e;
        lsum += e;
    }
    const float L = block_sum(lsum, red);
    // Phase 4: weighted sum of V; output zeros if selection was empty (L == 0).
    for (int d = t; d < head_dim; d += THREADS) {
        float acc = 0.f;
        if (L > 0.f) {
            for (int i = 0; i < n_sel; ++i) {
                if (sc[i] == 0.f) continue;
                const int64_t row = cell_row(table, table_len, ids[i], kvh, n_kv_heads, page_size);
                acc += sc[i] * h2f(vpool[row * head_dim + d]);
            }
            acc /= L;
        }
        out[(int64_t)h * head_dim + d] = acc;
    }
}

// ---- gate --------------------------------------------------------------------------------------------
// qsa_gate_apply_kernel: element-wise out[i] *= sigmoid(gate_as_f16[i]).
// Gate index = second half of each 2*head_dim query row (gateIdx = h*(2*hd) + hd + d).
__global__ void qsa_gate_apply_kernel(float* out, const uint16_t* gate, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= 1.f / (1.f + expf(-h2f(gate[i])));
}
// qsa_gate_apply_f32_kernel: same but gate is fp32.
__global__ void qsa_gate_apply_f32_kernel(float* out, const float* gate, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= 1.f / (1.f + expf(-gate[i]));
}

}  // namespace (anonymous)

// ---- step state (host API) ---------------------------------------------------------------------------
// step_scratch: persistent device scratch allocation; grows on demand, never shrunk, nullptr on failure.
void* step_scratch(size_t bytes) {
    static void* buf = nullptr;
    static size_t cap = 0;
    if (bytes == 0) bytes = 1;
    if (bytes > cap) {
        void* nb = nullptr;
        if (cudaMalloc(&nb, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        if (buf) cudaFree(buf);
        buf = nb;
        cap = bytes;
    }
    return buf;
}
// qsa_step_fill: device-side fill — derives n_kv, n_bid, width from pos (entry 0) already on device.
int qsa_step_fill(int32_t* dev_step, int top_k, int r, void* stream) {
    if (!dev_step || top_k <= 0 || r <= 0) return fail("qsa_step_fill: bad arguments", -1);
    qsa_step_fill_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(dev_step, top_k, r);
    return check_launch("qsa_step_fill");
}
// step_upload_raw: copies a fully computed Step to the device (synchronised; `s` may be a local).
int step_upload_raw(int32_t* dev_step, const Step& s, void* stream) {
    if (!dev_step) return fail("step_upload_raw: null step", -1);
    const cudaError_t e = cudaMemcpyAsync(dev_step, &s, sizeof(Step), cudaMemcpyHostToDevice,
                                          (cudaStream_t)stream);
    if (e != cudaSuccess) return (int)e;
    return check_sync(stream, "step_upload_raw");
}
// step_upload: uploads pos then fills the remaining three fields on the device.
int step_upload(int32_t* dev_step, int pos, int top_k, int r, void* stream) {
    if (!dev_step || pos < 0 || top_k <= 0 || r <= 0) return fail("step_upload: bad arguments", -1);
    const Step seed{pos, 0, 0, 0};
    const int rc = step_upload_raw(dev_step, seed, stream);
    return rc ? rc : qsa_step_fill(dev_step, top_k, r, stream);
}
// step_upload_width: overwrites only the width entry (entry 3); synchronised.
int step_upload_width(int32_t* dev_step, int width, void* stream) {
    if (!dev_step || width < 0) return fail("step_upload_width: bad arguments", -1);
    const cudaError_t e = cudaMemcpyAsync(dev_step + 3, &width, sizeof(int),
                                          cudaMemcpyHostToDevice, (cudaStream_t)stream);
    if (e != cudaSuccess) return (int)e;
    return check_sync(stream, "step_upload_width");
}

// ---- fp16 paged KV (host API) ------------------------------------------------------------------------
// kv_append: grid = kv_heads blocks, THREADS threads/block; no validation (use kv_append_step).
int kv_append(const float* src, uint16_t* pool, const int32_t* table, int64_t table_len, int pos,
              int kv_heads, int head_dim, int page_size, int64_t pool_rows, void* stream) {
    kv_append_kernel<<<kv_heads, THREADS, 0, (cudaStream_t)stream>>>(
        src, pool, table, table_len, pos, kv_heads, head_dim, page_size, pool_rows);
    return check_launch("kv_append");
}
// kv_append_step: validated kv_append; rejects bad geometry and out-of-range pos.
int kv_append_step(const float* src, uint16_t* pool, const int32_t* table, int64_t table_len, int pos,
                   int kv_heads, int head_dim, int page_size, int64_t pool_rows, void* stream) {
    const Shape s{kv_heads, head_dim, page_size, table_len, pool_rows};
    if (!validate(s, src, pool, table) || pos < 0 || pos / page_size >= table_len)
        return fail("kv_append_step: rejected", -1);
    return kv_append(src, pool, table, table_len, pos, kv_heads, head_dim, page_size, pool_rows, stream);
}
// kv_gather: flat grid over n_ids * kv_heads * head_dim elements; no validation.
int kv_gather(const uint16_t* pool, const int32_t* table, int64_t table_len, const int32_t* ids,
              int n_ids, int kv_heads, int head_dim, int page_size, int64_t pool_rows,
              float* out, void* stream) {
    const int64_t total = (int64_t)n_ids * kv_heads * head_dim;
    kv_gather_kernel<<<grid_for(total, THREADS), THREADS, 0, (cudaStream_t)stream>>>(
        pool, table, table_len, ids, n_ids, kv_heads, head_dim, page_size, pool_rows, out);
    return check_launch("kv_gather");
}
// kv_gather_step: validated kv_gather.
int kv_gather_step(const uint16_t* pool, const int32_t* table, int64_t table_len, const int32_t* ids,
                   int n_ids, int kv_heads, int head_dim, int page_size, int64_t pool_rows,
                   float* out, void* stream) {
    const Shape s{kv_heads, head_dim, page_size, table_len, pool_rows};
    if (!validate(s, pool, out, table) || !ids || n_ids <= 0)
        return fail("kv_gather_step: rejected", -1);
    return kv_gather(pool, table, table_len, ids, n_ids, kv_heads, head_dim, page_size, pool_rows, out, stream);
}

// ---- indexer (host API) ------------------------------------------------------------------------------
// indexer_key_append: validates then launches the 128-thread kernel.
// eps must be strictly positive (guards against zero-mean pooled keys producing NaN after RMS).
int indexer_key_append(const float* key, float* tail, float* pooled, int pos, int max_cells,
                       float eps, void* stream) {
    if (!key || !tail || !pooled || pos < 0 || pos >= max_cells || !(eps > 0.f))
        return fail("indexer_key_append: rejected", -1);
    indexer_key_append_kernel<<<1, kKeyDim, 0, (cudaStream_t)stream>>>(
        key, tail, pooled, pos, max_cells, eps);
    return check_launch("indexer_key_append");
}
// qsa_index: launch one block per pooled row (nb = n_bid + 1 when tail exists); no validation.
int qsa_index(const float* pooled, const float* q, const float* hw, int n_kv,
              float* cell_scores, void* stream) {
    const int nb = n_kv / kBlockR + (n_kv % kBlockR != 0);
    qsa_index_kernel<<<nb, kKeyDim, 0, (cudaStream_t)stream>>>(pooled, q, hw, n_kv, cell_scores);
    return check_launch("qsa_index");
}
// qsa_index_step: validated qsa_index; rejects insufficient pooled rows.
int qsa_index_step(const float* pooled, const float* q, const float* hw, int n_kv, int rows,
                   float* cell_scores, void* stream) {
    const int nb = n_kv / kBlockR + (n_kv % kBlockR != 0);
    if (!pooled || !q || !hw || !cell_scores || n_kv <= 0 || rows < nb)
        return fail("qsa_index_step: rejected", -1);
    return qsa_index(pooled, q, hw, n_kv, cell_scores, stream);
}
// topk_512: one block of TOPK_THREADS; no validation.
int topk_512(const float* scores, int n, int width, int32_t* out_ids, int32_t* n_out, void* stream) {
    topk_kernel<<<1, TOPK_THREADS, 0, (cudaStream_t)stream>>>(scores, n, width, out_ids, n_out);
    return check_launch("topk_512");
}
// topk_512_step: validated topk_512; rejects width above kMaxWidth.
int topk_512_step(const float* scores, int n, int width, int32_t* out_ids, int32_t* n_out,
                  void* stream) {
    if (!scores || !out_ids || !n_out || n <= 0 || width <= 0 || width > kMaxWidth)
        return fail("topk_512_step: rejected", -1);
    return topk_512(scores, n, width, out_ids, n_out, stream);
}

// ---- attention / gate (host API) ---------------------------------------------------------------------
// qsa_attend: dynamic smem = (n_sel + 32) floats for scores and warp-reduction scratch.
int qsa_attend(const float* q, const uint16_t* kpool, const uint16_t* vpool, const int32_t* table,
               int64_t table_len, const int32_t* ids, int n_sel, int n_head, int n_kv_heads,
               int head_dim, int page_size, int64_t pool_rows, float scale, float* out,
               void* stream) {
    const size_t smem = ((size_t)n_sel + 32) * sizeof(float);
    qsa_attend_kernel<<<n_head, THREADS, smem, (cudaStream_t)stream>>>(
        q, kpool, vpool, table, table_len, ids, n_sel, n_head, n_kv_heads,
        head_dim, page_size, pool_rows, scale, out);
    return check_launch("qsa_attend");
}
// qsa_attend_step: validated qsa_attend.
int qsa_attend_step(const float* q, const uint16_t* kpool, const uint16_t* vpool,
                    const int32_t* table, int64_t table_len, const int32_t* ids, int n_sel,
                    int n_head, int n_kv_heads, int head_dim, int page_size, int64_t pool_rows,
                    float scale, float* out, void* stream) {
    const Shape s{n_kv_heads, head_dim, page_size, table_len, pool_rows};
    if (!validate(s, kpool, vpool, table) || !q || !ids || !out || n_sel <= 0 ||
        n_sel > kMaxWidth || n_head <= 0 || n_head % n_kv_heads != 0 || !(scale == scale))
        return fail("qsa_attend_step: rejected", -1);
    return qsa_attend(q, kpool, vpool, table, table_len, ids, n_sel, n_head, n_kv_heads,
                      head_dim, page_size, pool_rows, scale, out, stream);
}
// qsa_gate_apply: element-wise multiply out[i] by sigmoid(gate_as_fp16[i]) for i < n.
int qsa_gate_apply(float* out, const uint16_t* gate, int64_t n, void* stream) {
    if (!out || !gate || n <= 0) return fail("qsa_gate_apply: rejected", -1);
    qsa_gate_apply_kernel<<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t)stream>>>(out, gate, n);
    return check_launch("qsa_gate_apply");
}
// qsa_gate_apply_f32: same gate operation with fp32 gate values.
int qsa_gate_apply_f32(float* out, const float* gate, int64_t n, void* stream) {
    if (!out || !gate || n <= 0) return fail("qsa_gate_apply_f32: rejected", -1);
    qsa_gate_apply_f32_kernel<<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t)stream>>>(
        out, gate, n);
    return check_launch("qsa_gate_apply_f32");
}

}  // namespace qsa_step
}  // namespace baloon

