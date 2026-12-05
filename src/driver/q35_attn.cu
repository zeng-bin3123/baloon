// q35_attn.cu - kv_cache_init and kv_cache_free from include/baloon/q35_attn.hpp
// (uintegration01529aaa82b9). The attn_step template is defined inline in the header;
// it is instantiated by generate_cli.cpp when called with baloon::q35::Layer.
#include "baloon/q35_attn.hpp"    // KvCache, kv_cache_free, kv_cache_init declarations; ql::
// attn_step is a plain function now, defined at the end of this file; q35_attn.hpp includes no .cuh, so this file
// includes the model types and the qsa_layer step functions itself (the .cuh has no include guard: included once here).
#include "baloon/q35_model.hpp"
// The geometry header's file-scope test constants (H, HD, NKV, ...) are not used here; keep them out of this TU.
#define QSA_NO_GLOBAL_CONSTS 1
#include "qsa_bf16_layer_detail.cuh"
// u7991572426's prompt-path kernels (split_q_kernel, to_f16_kernel) and their baloon::pk launchers. The generate_cli
// link holds no prefill_kernels.o, so this TU compiles them once; their only other external names are baloon::pk ones
// (bf16_native.cu keeps its launcher out without BALOON_KG_UNITY), which nothing else in that link defines.
#include "prefill/kernels.cu"
#include <cmath>

#include <vector>

namespace baloon {
namespace q35 {

namespace ql = baloon::kg::qsa_layer;

namespace {
template <class T> cudaError_t dalloc(T*& p, size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T));
}
// The baloon::pk launchers take no stream: they launch on the legacy default stream, which already orders itself with
// every blocking stream. For a non-blocking s the call is fenced by hand: s drains first, then the default stream.
template <class F> cudaError_t on_legacy_stream(cudaStream_t s, F&& launch) {
    unsigned flags = 0;
    const bool fence = s && cudaStreamGetFlags(s, &flags) == cudaSuccess && (flags & cudaStreamNonBlocking);
    if (fence) { const cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e; }
    if (launch() != 0) { const cudaError_t e = cudaGetLastError(); return e != cudaSuccess ? e : cudaErrorLaunchFailure; }
    return fence ? cudaStreamSynchronize(0) : cudaSuccess;
}
}  // namespace

void kv_cache_free(KvCache& c) {
    void* ptrs[] = {
        c.pool, c.table, c.ids, c.n_ids, c.rope_table,
        c.qfull, c.q, c.gate, c.k, c.v, c.qn, c.kn,
        c.qpad, c.out_pad, c.attn, c.scratch,
        c.xb, c.attnb, c.gate16
    };
    for (void* p : ptrs) if (p) cudaFree(p);
    c = KvCache{};
}

bool kv_cache_init(KvCache& c, int max_ctx, cudaStream_t s, std::string& err) {
    kv_cache_free(c);
    if (max_ctx <= 0) { err = "kv_cache_init: max_ctx must be positive"; return false; }
    const int ps    = c.page_size;
    const int pages = (max_ctx + ps - 1) / ps;
    c.max_ctx   = max_ctx;
    c.cap       = pages * ps;
    // pool_rows covers both K and V halves: each half is pages * kNKV * page_size rows.
    c.pool_rows = 2LL * pages * ql::kNKV * ps;
    const int padHeads = ql::kNKV * ql::kAttnG;  // 2*12=24

    cudaError_t e = cudaSuccess;
    auto A = [&](cudaError_t r) { if (e == cudaSuccess) e = r; };

    A(dalloc(c.pool,       (size_t)c.pool_rows * ql::kHeadDim));
    A(dalloc(c.table,      pages));
    A(dalloc(c.ids,        c.cap));
    A(dalloc(c.n_ids,      1));
    A(dalloc(c.rope_table, (size_t)c.cap * ql::kRot));
    A(dalloc(c.qfull,   ATTN_SPLITQ_IN));
    A(dalloc(c.q,       ATTN_SPLITQ_OUT)); A(dalloc(c.gate, ATTN_SPLITQ_OUT));
    A(dalloc(c.qn,      ql::kQDim));    A(dalloc(c.attn, ql::kQDim));
    A(dalloc(c.k,       ql::kKVDim));   A(dalloc(c.v,    ql::kKVDim));
    A(dalloc(c.kn,      ql::kKVDim));
    A(dalloc(c.qpad,    (size_t)padHeads * ql::kHeadDim));
    A(dalloc(c.out_pad, (size_t)padHeads * ql::kHeadDim));
    A(dalloc(c.scratch, (size_t)baloon::attn_kernels::qsa_scratch_floats(c.cap, padHeads)));
    A(dalloc(c.xb,      ql::kHidden));
    A(dalloc(c.attnb,   ql::kQDim));
    A(dalloc(c.gate16,  ql::kQDim));

    if (e != cudaSuccess) {
        err = std::string("kv_cache_init: ") + cudaGetErrorString(e);
        kv_cache_free(c);
        return false;
    }

    // Identity page table and cell ids.
    std::vector<int32_t> h(c.cap);
    for (int i = 0; i < c.cap; ++i) h[i] = i;
    const int32_t ncap = c.cap;
    A(cudaMemcpyAsync(c.table,  h.data(),  pages * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    A(cudaMemcpyAsync(c.ids,    h.data(),  c.cap * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    A(cudaMemcpyAsync(c.n_ids, &ncap,      sizeof(int32_t),         cudaMemcpyHostToDevice, s));
    A(cudaMemsetAsync(c.pool, 0, (size_t)c.pool_rows * ql::kHeadDim * sizeof(uint16_t), s));
    // split_q_kernel reads all 24 heads' rows; q_proj fills [0, 8192), the tail it reads stays zero.
    A(cudaMemsetAsync(c.qfull, 0, (size_t)ATTN_SPLITQ_IN * sizeof(float), s));
    // RoPE table positions 0..cap-1: rot 64, theta 1e7.
    A(baloon::kg::build_rope_table(c.rope_table, c.cap, ql::kRot, ql::kTheta, s));
    A(cudaStreamSynchronize(s));  // h and ncap are stack locals

    if (e != cudaSuccess) {
        err = std::string("kv_cache_init: ") + cudaGetErrorString(e);
        kv_cache_free(c);
        return false;
    }
    return true;
}


static_assert(ATTN_HIDDEN == ql::kHidden && ATTN_HEADS == ql::kHeads && ATTN_HEAD_DIM == ql::kHeadDim, "geometry");
static_assert(ATTN_KV_HEADS == ql::kNKV && ATTN_GROUP == ql::kG && ATTN_ROT == ql::kRot, "geometry");
static_assert(ATTN_Q_ROWS == ql::kQRows && ATTN_Q_DIM == ql::kQDim && ATTN_KV_DIM == ql::kKVDim, "geometry");
static_assert(ATTN_THETA == ql::kTheta && ATTN_EPS == ql::kEps && ATTN_SCALE == ql::kScale, "geometry");

namespace {
// The layer's self_attn tensors as the weights part loads them: BF16 row-major matrices, q_norm / k_norm as f32 1+w.
ql::AttnLayerWeights attn_weights_of(const Layer& L) {
    ql::AttnLayerWeights w{};
    w.q_proj = L.attn.q_proj;   // [8192, 2048]
    w.k_proj = L.attn.k_proj;   // [512, 2048]
    w.v_proj = L.attn.v_proj;   // [512, 2048]
    w.o_proj = L.attn.o_proj;   // [2048, 4096]
    w.q_norm = L.attn.q_norm;   // [256] f32 1+w
    w.k_norm = L.attn.k_norm;   // [256] f32 1+w
    return w;
}
// Interleaved M-RoPE of the model (mrope_interleaved, mrope_section [11,11,10]): frequency i takes the h position
// when i%3==1 and i < 3*11, the w position when i%3==2 and i < 3*10, and the t position otherwise.
double mrope_angle(int i, int t, int h, int w) {
    int p = t;
    if (i % 3 == 1 && i < 3 * 11) p = h;
    else if (i % 3 == 2 && i < 3 * 10) p = w;
    return (double)p * std::pow((double)ATTN_THETA, -2.0 * i / ATTN_ROT);
}
double neox_angle(int i, int pos) { return (double)pos * std::pow((double)ATTN_THETA, -2.0 * i / ATTN_ROT); }
}  // namespace

// For text, M-RoPE with t = h = w equals the NeoX rope: every one of the 32 frequencies gets the same angle.
bool mrope_text_equals_neox(int pos) {
    for (int i = 0; i < ATTN_ROT / 2; ++i)
        if (mrope_angle(i, pos, pos, pos) != neox_angle(i, pos)) return false;
    return true;
}

// Forgets every cached position (a new sequence) without reallocating.
cudaError_t kv_cache_reset(KvCache& c, cudaStream_t s) {
    if (!c.pool) return cudaErrorInvalidValue;
    return cudaMemsetAsync(c.pool, 0, (size_t)c.pool_rows * ATTN_HEAD_DIM * sizeof(uint16_t), s);
}

cudaError_t attn_step(const Layer& layer, KvCache& c, int pos, const float* xn_dev, float* out_dev, cudaStream_t s) {
    // The full-attention mixer is for the layers with i%4==3 only.
    if (!layer.full_attn || !xn_dev || !out_dev || !c.pool) return cudaErrorInvalidValue;
    if (pos < 0 || pos >= c.max_ctx) return cudaErrorInvalidValue;
    // For text, M-RoPE with t=h=w equals the NeoX rope run below.
    if (!mrope_text_equals_neox(pos)) return cudaErrorInvalidValue;
    const ql::AttnLayerWeights w = attn_weights_of(layer);
    if (!w.q_proj || !w.k_proj || !w.v_proj || !w.o_proj || !w.q_norm || !w.k_norm) return cudaErrorInvalidValue;
    const int64_t pages = c.cap / c.page_size;
    const int64_t half = c.pool_rows / 2;
    cudaError_t e;
#define Q35_ATRY(x) do { if ((e = (x)) != cudaSuccess) return e; } while (0)
    // q_proj gives 8192 values, read per head h as [query 256 | gate 256] (rows h*512 + d and h*512 + 256 + d;
    // interleaved per head, not two halves of 4096). xb = bf16(xn) is left for k_proj / v_proj.
    Q35_ATRY(baloon::kg::f32_to_bf16_bulk(xn_dev, c.xb, ATTN_HIDDEN, s));
    Q35_ATRY(baloon::kg::bf16_gemv(c.xb, w.q_proj, c.qfull, ATTN_HIDDEN, ATTN_Q_ROWS, s));
    // u7991572426 split_q_kernel, one token: q[h*256+d] = qfull[h*512+d], gate[h*256+d] = qfull[h*512+256+d].
    Q35_ATRY(on_legacy_stream(s, [&] { return baloon::pk::split_q(c.qfull, c.q, c.gate, 1); }));
    // k and v come from k_proj and v_proj (512 each).
    Q35_ATRY(ql::kv_proj(w.k_proj, w.v_proj, c.xb, c.k, c.v, s));
    // q_norm and k_norm are RMSNorm over 256 with the (1+w) weights from the loader, eps 1e-6.
    // pcd027bc02f weighted_rms_norm (gr_native_norm.cu): one row per head, y = x / sqrt(mean(x^2) + eps) * w,
    // q [16 x 256] with q_norm, k [2 x 256] with k_norm, out of place into qn / kn.
    Q35_ATRY(baloon::kg::native_gr_rms_norm_weighted(c.q, w.q_norm, c.qn, ATTN_HEADS, ATTN_HEAD_DIM, ATTN_EPS, s));
    Q35_ATRY(baloon::kg::native_gr_rms_norm_weighted(c.k, w.k_norm, c.kn, ATTN_KV_HEADS, ATTN_HEAD_DIM, ATTN_EPS, s));
    // Partial NeoX rotate-half RoPE on the first 64 of 256 dims, inv_freq = 1e7^(-2i/64) (the rope table
    // kv_cache_init builds), position = token index (c.ids + pos holds pos on the device).
    Q35_ATRY(ql::apply_rope(c.qn, c.kn, c.rope_table, c.ids + pos, s));
    // k and v are appended to the cache at cell pos.
    // u02c65ed515 kv_append_kernel (ilu_qsa_step.cu, qsa_step::kv_append): one block per kv head writes the f32 row
    // as fp16 at cell pos of the page table; k into the first half of the pool, v into the second.
    if (pos / c.page_size >= pages) return cudaErrorInvalidValue;
    if (baloon::qsa_step::kv_append(c.kn, c.pool, c.table, pages, pos, ATTN_KV_HEADS, ATTN_HEAD_DIM, c.page_size,
                                    half, (void*)s) != 0)
        return cudaErrorLaunchFailure;
    if (baloon::qsa_step::kv_append(c.v, c.pool + half * ATTN_HEAD_DIM, c.table, pages, pos, ATTN_KV_HEADS,
                                    ATTN_HEAD_DIM, c.page_size, half, (void*)s) != 0)
        return cudaErrorLaunchFailure;
    // GQA (q head h uses kv head h/8), scale 1/sqrt(256), causal over positions 0..pos (n_cells = pos + 1).
    Q35_ATRY(ql::dense_attend(c.qn, c.pool, c.pool + half * ATTN_HEAD_DIM, c.table, pages, c.ids, c.n_ids,
                              pos + 1, c.cap, c.page_size, half, c.qpad, c.out_pad, c.attn, c.scratch, s));
    // The output is multiplied by sigmoid(gate).
    // u02c65ed515 qsa_gate_apply_kernel (ilu_qsa_step.cu): attn[i] *= sigmoid(gate[i]) with the gate as fp16 bits,
    // which u7991572426 to_f16_kernel writes from the f32 gate split_q_kernel left.
    Q35_ATRY(on_legacy_stream(s, [&] { return baloon::pk::to_f16(c.gate, c.gate16, ATTN_Q_DIM); }));
    if (baloon::qsa_step::qsa_gate_apply(c.attn, c.gate16, ATTN_Q_DIM, (void*)s) != 0) return cudaErrorLaunchFailure;
    // out = o_proj . o [2048 x 4096]; the driver adds it to the residual.
    Q35_ATRY(ql::o_proj(w.o_proj, c.attn, c.attnb, out_dev, s));
#undef Q35_ATRY
    return cudaSuccess;
}

}  // namespace q35
}  // namespace baloon
