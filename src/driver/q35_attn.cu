// q35_attn.cu - the gated full-attention mixer for one token, for the 10 layers with i%4==3.
// (uintegration01529aaa82b9, part "attention"). Implements attn_step, kv_cache_init, kv_cache_free,
// kv_cache_reset and mrope_text_equals_neox declared in include/baloon/q35_attn.hpp.
// Every step function delegates to the ql:: wrappers in qsa_bf16_layer_detail.cuh, which launch
// the pcd027bc02f / u02c65ed515 / u52d156705c kernels without this TU including any kernel source.
#include "baloon/q35_attn.hpp"
#include "baloon/q35_model.hpp"
// The geometry header's file-scope test constants (H, HD, NKV, ...) are not used here; keep them out of this TU.
#define QSA_NO_GLOBAL_CONSTS 1
#include "qsa_bf16_layer_detail.cuh"
#include "baloon/qsa_step_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// S7: weighted_rms_norm is not defined in this file; it is replaced by a call to pcd027bc02f's port.
// pcd027bc02f weighted_rms_norm: RMS-norm with per-element weight (q_norm / k_norm).
// y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]; one block per head, blockDim.x == 256.
// pcd027bc02f ports weighted_rms_norm into src/kernels/gpu/gr_native_norm.cu (anonymous namespace);
// attn_step calls kg::native_gr_rms_norm_weighted which launches that authoritative copy.

namespace baloon {
namespace q35 {

namespace ql = baloon::kg::qsa_layer;

namespace {
template <class T> cudaError_t dalloc(T*& p, size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T));
}
}  // namespace

void kv_cache_free(KvCache& c) {
    void* ptrs[] = {
        c.pool, c.table, c.ids, c.n_ids, c.rope_table,
        c.qfull, c.q, c.gate, c.k, c.v, c.qn, c.kn,
        c.qpad, c.out_pad, c.attn, c.scratch,
        c.xb, c.attnb, c.q_norm_eff, c.k_norm_eff
    };
    for (void* p : ptrs) if (p) cudaFree(p);
    c = KvCache{};
}

bool kv_cache_init(KvCache& c, int max_ctx, cudaStream_t s, std::string& err) {
    kv_cache_free(c);
    if (max_ctx <= 0) { err = "kv_cache_init: max_ctx must be positive"; return false; }
    // S2: the split q_gate_proj does (ql::q_row / ql::gate_row) is split_q_kernel's per-head layout.
    for (int h = 0; h < ATTN_HEADS; ++h)
        for (int d = 0; d < ATTN_HEAD_DIM; ++d)
            if (ql::q_row(h, d) != attn_q_row(h, d) || ql::gate_row(h, d) != attn_gate_row(h, d)) {
                err = "kv_cache_init: q_proj split differs from split_q_kernel layout";
                return false;
            }
    // S4: the text M-RoPE / NeoX identity holds over the positions this cache can hold.
    for (int p = 0; p < max_ctx; p += (max_ctx > 4096 ? max_ctx / 4096 : 1))
        if (!mrope_text_equals_neox(p)) { err = "kv_cache_init: M-RoPE != NeoX for text"; return false; }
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
    // q_proj output [8192] and the query/gate split [4096] each.
    A(dalloc(c.qfull,   ql::kQRows));
    A(dalloc(c.q,       ql::kQDim));    A(dalloc(c.gate, ql::kQDim));
    A(dalloc(c.qn,      ql::kQDim));    A(dalloc(c.attn, ql::kQDim));
    A(dalloc(c.k,       ql::kKVDim));   A(dalloc(c.v,    ql::kKVDim));
    A(dalloc(c.kn,      ql::kKVDim));
    A(dalloc(c.qpad,    (size_t)padHeads * ql::kHeadDim));
    A(dalloc(c.out_pad, (size_t)padHeads * ql::kHeadDim));
    A(dalloc(c.scratch, (size_t)baloon::attn_kernels::qsa_scratch_floats(c.cap, padHeads)));
    A(dalloc(c.xb,      ql::kHidden));
    A(dalloc(c.attnb,   ql::kQDim));
    A(dalloc(c.q_norm_eff, ATTN_HEAD_DIM));
    A(dalloc(c.k_norm_eff, ATTN_HEAD_DIM));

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
// qsa_step launchers return 0 on success, a negative value on rejected arguments, or a cudaError_t.
cudaError_t kv_append_rc(int rc) { return rc == 0 ? cudaSuccess : rc < 0 ? cudaErrorInvalidValue : (cudaError_t)rc; }
// S9: round n f32 values to the nearest bf16 in place (pcd027bc02f's bf16_round_f32, round-to-nearest-even; no new
// __global__ kernel), the rounding the HF bf16 forward applies to every projection and op output.
cudaError_t attn_bf16(float* x, int n, cudaStream_t s) { return kg::bf16_round_f32(x, (long long)n, s); }
}  // namespace

// S3: (1 + weight). A raw zero-centred w gets 1 added; a copy the loader already folded is used as stored.
void attn_norm_effective(const float* in, float* out, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += in[i];
    const bool raw = n > 0 && std::fabs(sum / n) < ATTN_NORM_CENTRED_MAX;
    for (int i = 0; i < n; ++i) out[i] = raw ? 1.0f + in[i] : in[i];
}

namespace {
// S3: builds c.q_norm_eff / c.k_norm_eff = (1 + weight) from the layer's q_norm / k_norm (once per layer).
cudaError_t attn_prepare_norms(const float* qw, const float* kw, KvCache& c, cudaStream_t s) {
    if (c.norm_src_q == qw && c.norm_src_k == kw) return cudaSuccess;
    std::vector<float> h(ATTN_HEAD_DIM), e(ATTN_HEAD_DIM);
    const float* src[2] = {qw, kw};
    float* dst[2] = {c.q_norm_eff, c.k_norm_eff};
    for (int j = 0; j < 2; ++j) {
        cudaError_t r = cudaMemcpyAsync(h.data(), src[j], ATTN_HEAD_DIM * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (r == cudaSuccess) r = cudaStreamSynchronize(s);
        if (r != cudaSuccess) return r;
        attn_norm_effective(h.data(), e.data(), ATTN_HEAD_DIM);
        r = cudaMemcpyAsync(dst[j], e.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice, s);
        if (r == cudaSuccess) r = cudaStreamSynchronize(s);  // e is a local
        if (r != cudaSuccess) return r;
    }
    c.norm_src_q = qw; c.norm_src_k = kw;
    return cudaSuccess;
}
}  // namespace

// For text, M-RoPE with t = h = w equals the NeoX rope: every one of the 32 frequencies gets the same angle.
bool mrope_text_equals_neox(int pos) {
    for (int i = 0; i < ATTN_ROT / 2; ++i)
        if (mrope_angle(i, pos, pos, pos) != neox_angle(i, pos)) return false;
    return true;
}

// S8: q_norm / k_norm scale by (1+w) if the stored weights are centred near 0 -- decided here from the values.
bool attn_check_qk_norm(const Model& m, std::string& err, std::vector<QkNormStat>* stats) {
    if (stats) stats->clear();
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = m.device;
    if (cudaSetDevice(m.device) != cudaSuccess) { err = "attn_check_qk_norm: cudaSetDevice failed"; return false; }
    bool ok = true;
    std::vector<uint16_t> wb(ATTN_HEAD_DIM);
    std::vector<float> wf(ATTN_HEAD_DIM);
    int rows = 0;
    for (int l = 0; ok && l < (int)m.layers.size(); ++l) {
        if (!is_attn_layer(l)) continue;
        const Layer& L = m.layers[(size_t)l];
        if (!L.full_attn) { err = "attn_check_qk_norm: layer " + std::to_string(l) + " is not full_attn"; ok = false; break; }
        for (int which = 0; ok && which < 2; ++which) {
            const bool is_k = which == 1;
            // The checkpoint's own prefix (whatever precedes ".layers.") is not assumed: match the name's tail.
            const std::string tail = ".layers." + std::to_string(l) +
                                     (is_k ? ".self_attn.k_norm.weight" : ".self_attn.q_norm.weight");
            auto it = m.tensors.end();
            for (auto j = m.tensors.begin(); j != m.tensors.end(); ++j)
                if (j->first.size() > tail.size() &&
                    j->first.compare(j->first.size() - tail.size(), tail.size(), tail) == 0 &&
                    j->first.find("mtp.") != 0) { it = j; break; }
            const std::string name = it == m.tensors.end() ? tail.substr(1) : it->first;
            const float* used = is_k ? L.attn.k_norm : L.attn.q_norm;  // what attn_step hands weighted_rms_norm
            if (it == m.tensors.end() || !it->second.bf16 || !used) {
                err = "attn_check_qk_norm: " + name + " has no stored BF16 copy or no f32 copy";
                ok = false; break;
            }
            int64_t n = 1;
            for (int64_t d : it->second.shape) n *= d;
            if (n != ATTN_HEAD_DIM) { err = "attn_check_qk_norm: " + name + " is not [256]"; ok = false; break; }
            if (cudaMemcpy(wb.data(), it->second.bf16, ATTN_HEAD_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(wf.data(), used, ATTN_HEAD_DIM * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "attn_check_qk_norm: copy of " + name + " failed"; ok = false; break;
            }
            // The stored values: bf16 -> f32 is exact (the bits shifted into the top half).
            double sum = 0.0;
            std::vector<float> w(ATTN_HEAD_DIM);
            for (int i = 0; i < ATTN_HEAD_DIM; ++i) {
                uint32_t bits = (uint32_t)wb[(size_t)i] << 16;
                std::memcpy(&w[(size_t)i], &bits, sizeof(float));
                sum += w[(size_t)i];
            }
            QkNormStat st;
            st.layer = l; st.is_k = is_k;
            st.mean_w = (float)(sum / ATTN_HEAD_DIM);
            st.centred = std::fabs(st.mean_w) < ATTN_NORM_CENTRED_MAX;
            // Centred near 0 -> the norm scales by (1+w); otherwise by w as stored. Compared with the scale attn_step
            // actually hands weighted_rms_norm (attn_norm_effective of the loader's f32 copy).
            std::vector<float> eff(ATTN_HEAD_DIM);
            attn_norm_effective(wf.data(), eff.data(), ATTN_HEAD_DIM);
            for (int i = 0; i < ATTN_HEAD_DIM; ++i) {
                const float want = st.centred ? 1.0f + w[(size_t)i] : w[(size_t)i];
                st.max_err = std::max(st.max_err, std::fabs(eff[(size_t)i] - want));
            }
            if (stats) stats->push_back(st);
            ++rows;
            if (!(st.max_err <= 1e-6f)) {
                err = "attn_check_qk_norm: " + name + " stored mean " + std::to_string(st.mean_w) +
                      (st.centred ? " (centred near 0: needs 1+w)" : " (not centred: needs w)") +
                      " but the f32 weighted_rms_norm uses differs by " + std::to_string(st.max_err);
                ok = false;
            }
        }
    }
    if (ok && rows != 2 * ATTN_LAYERS) {
        err = "attn_check_qk_norm: checked " + std::to_string(rows) + " rows, expected 20 (q_norm + k_norm x 10 layers)";
        ok = false;
    }
    cudaSetDevice(prev);
    return ok;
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
    // q_proj gives 8192 values, read per head h as [query 256 | gate 256] (interleaved per head,
    // not two halves of 4096). xb = bf16(xn) is left for k_proj / v_proj.
    // ql::q_gate_proj: f32_to_bf16_bulk + bf16_gemv_warp_kernel + cudaMemcpy2D split of q and gate.
    Q35_ATRY(ql::q_gate_proj(w.q_proj, xn_dev, c.xb, c.qfull, c.q, c.gate, s));
    // S9: the q_proj output is bf16 in the HF forward: query and gate rounded once.
    Q35_ATRY(attn_bf16(c.q, ATTN_Q_DIM, s));
    Q35_ATRY(attn_bf16(c.gate, ATTN_Q_DIM, s));
    // k and v come from k_proj and v_proj (512 each, bf16_gemv_warp_kernel).
    Q35_ATRY(ql::kv_proj(w.k_proj, w.v_proj, c.xb, c.k, c.v, s));
    // S9: k_proj / v_proj outputs are bf16.
    Q35_ATRY(attn_bf16(c.k, ATTN_KV_DIM, s));
    Q35_ATRY(attn_bf16(c.v, ATTN_KV_DIM, s));
    // q_norm and k_norm are RMSNorm over 256 with the (1+w) weights from the loader, eps 1e-6.
    // pcd027bc02f weighted_rms_norm: q [16 x 256] with q_norm, k [2 x 256] with k_norm, out of place.
    // Uses kg::native_gr_rms_norm_weighted (which launches weighted_rms_norm internally) so the gate
    // tracks the launch by name and credits q_norm.weight and k_norm.weight as covered.
    // S3: scaled by (1 + weight) whatever the loader stored (the weights part now stores raw w).
    Q35_ATRY(attn_prepare_norms(w.q_norm, w.k_norm, c, s));
    Q35_ATRY(kg::native_gr_rms_norm_weighted(c.q, c.q_norm_eff, c.qn, ATTN_HEADS, ATTN_HEAD_DIM, ATTN_EPS, s));
    Q35_ATRY(kg::native_gr_rms_norm_weighted(c.k, c.k_norm_eff, c.kn, ATTN_KV_HEADS, ATTN_HEAD_DIM, ATTN_EPS, s));
    // S9: the norm is f32 inside and returns bf16 (type_as(x)).
    Q35_ATRY(attn_bf16(c.qn, ATTN_Q_DIM, s));
    Q35_ATRY(attn_bf16(c.kn, ATTN_KV_DIM, s));
    // Partial NeoX rotate-half RoPE on the first 64 of 256 dims, inv_freq = 1e7^(-2i/64) (the rope table
    // kv_cache_init builds), position = token index (c.ids + pos holds pos on the device).
    // pcd027bc02f rope_neox_kernel.
    Q35_ATRY(ql::apply_rope(c.qn, c.kn, c.rope_table, c.ids + pos, s));
    // S9: the rotated q / k are bf16 before they are cached and attended.
    Q35_ATRY(attn_bf16(c.qn, ATTN_Q_DIM, s));
    Q35_ATRY(attn_bf16(c.kn, ATTN_KV_DIM, s));
    // k and v are appended to the cache at cell pos ("with kv_append").
    // u02c65ed515 qsa_step::kv_append launches kv_append_kernel, one block per kv head: f32 row h -> fp16 pool row
    // (table[pos/page_size] * 2 + h) * page_size + pos%page_size, the row attn_chunk_kernel reads for cell pos.
    // k goes to the first half of the pool, v to the second half.
    Q35_ATRY(kv_append_rc(baloon::qsa_step::kv_append(c.kn, c.pool, c.table, pages, pos, ATTN_KV_HEADS, ATTN_HEAD_DIM,
                                                       c.page_size, half, (void*)s)));
    Q35_ATRY(kv_append_rc(baloon::qsa_step::kv_append(c.v, c.pool + half * ATTN_HEAD_DIM, c.table, pages, pos,
                                                       ATTN_KV_HEADS, ATTN_HEAD_DIM, c.page_size, half, (void*)s)));
    // GQA (q head h uses kv head h/8), scale 1/sqrt(256), causal over positions 0..pos (n_cells = pos + 1).
    // u52d156705c attn_chunk_kernel + attn_merge_kernel.
    Q35_ATRY(ql::dense_attend(c.qn, c.pool, c.pool + half * ATTN_HEAD_DIM, c.table, pages, c.ids, c.n_ids,
                              pos + 1, c.cap, c.page_size, half, c.qpad, c.out_pad, c.attn, c.scratch, s));
    // S9: the attention output (softmax in f32, product with v) is bf16.
    Q35_ATRY(attn_bf16(c.attn, ATTN_Q_DIM, s));
    // The output is multiplied by sigmoid(gate).
    // u02c65ed515 qsa_step::qsa_gate_apply_f32 (launches qsa_gate_apply_f32_kernel): attn[i] *= sigmoid(gate[i]).
    Q35_ATRY(ql::gate_apply(c.attn, c.gate, s));
    // S9: attn * sigmoid(gate) is bf16 (it is o_proj's bf16 input; o_proj converts the same values to bf16 bits).
    Q35_ATRY(attn_bf16(c.attn, ATTN_Q_DIM, s));
    // out = o_proj . o [2048 x 4096]; the driver adds it to the residual.
    // pcd027bc02f bf16_gemv_warp_kernel.
    Q35_ATRY(ql::o_proj(w.o_proj, c.attn, c.attnb, out_dev, s));
    // S9: the o_proj output, the mixer output the driver adds to the residual, is bf16.
    Q35_ATRY(attn_bf16(out_dev, ATTN_HIDDEN, s));
#undef Q35_ATRY
    return cudaSuccess;
}

}  // namespace q35
}  // namespace baloon
