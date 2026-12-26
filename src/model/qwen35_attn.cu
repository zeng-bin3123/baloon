// qwen35_attn.cu - gated full attention of the self_attn layers (see qwen35_attn.hpp).
#include "qwen35_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "baloon/decode_attn_kernels.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"
#include "qwen35_bf16.hpp"

namespace baloon {
namespace qwen35 {
namespace {

constexpr int HD = kAttnHeadDim;
constexpr int G = attn_kernels::kG;                      // query heads per kv head the attention kernel is built for (12)
constexpr int kGroup = kAttnHeads / kAttnKvHeads;        // query heads per kv head of this model (8)
constexpr int kPadHeads = kAttnKvHeads * G;              // query rows the attention kernel reads (24)
static_assert(HD == attn_kernels::kHD, "attention kernel head_dim");
static_assert(kAttnHeads % kAttnKvHeads == 0 && kGroup <= G, "GQA group must fit the kernel's 12 heads per kv head");
static_assert(HD % 64 == 0, "one block of HD threads per head");

// Query head h of kv group h / 8 sits at row (h / 8) * 12 + h % 8 of the kernel's [n_kv * 12][256] query block; rows 8..11 of each
// group stay zero and their outputs are dropped.
__host__ __device__ __forceinline__ int pad_slot(int h) { return (h / kGroup) * G + h % kGroup; }

int fail(const char* what) {
    std::fprintf(stderr, "qwen35_attn: %s\n", what);
    return -1;
}
int ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return 0;
    std::fprintf(stderr, "qwen35_attn: %s: %s\n", what, cudaGetErrorString(e));
    return (int)e;
}
template <class T>
int dev_alloc(T** p, size_t n, const char* what) {
    return ck(cudaMalloc((void**)p, n * sizeof(T)), what);
}

}  // namespace

AttnTensorSpec attn_tensor_spec(int layer, AttnTensor t, const std::string& prefix) {
    const std::string p = prefix + "layers." + std::to_string(layer) + ".self_attn.";
    switch (t) {
        case kQProj: return {p + "q_proj.weight", (long long)kAttnHeads * 2 * kAttnHeadDim, kAttnHidden};
        case kKProj: return {p + "k_proj.weight", (long long)kAttnKvHeads * kAttnHeadDim, kAttnHidden};
        case kVProj: return {p + "v_proj.weight", (long long)kAttnKvHeads * kAttnHeadDim, kAttnHidden};
        case kOProj: return {p + "o_proj.weight", kAttnHidden, (long long)kAttnHeads * kAttnHeadDim};
        case kQNorm: return {p + "q_norm.weight", kAttnHeadDim, 0};
        case kKNorm: return {p + "k_norm.weight", kAttnHeadDim, 0};
        default: return {"", 0, 0};
    }
}

int AttnWorkspace::init(int ctx, cudaStream_t s) {
    if (ctx <= 0) return fail("init: ctx must be positive");
    release();
    int rc = ck(cudaGetDevice(&device_), "cudaGetDevice");
    if (!rc) rc = dev_alloc(&qfull_, (size_t)kAttnHeads * 2 * HD, "alloc qfull");
    if (!rc) rc = dev_alloc(&qpad_, (size_t)kPadHeads * HD, "alloc qpad");
    if (!rc) rc = dev_alloc(&gate_, (size_t)kAttnHeads * HD, "alloc gate");
    if (!rc) rc = dev_alloc(&kraw_, (size_t)kAttnKvHeads * HD, "alloc k");
    if (!rc) rc = dev_alloc(&vraw_, (size_t)kAttnKvHeads * HD, "alloc v");
    if (!rc) rc = dev_alloc(&qn_, (size_t)kPadHeads * HD, "alloc qn");
    if (!rc) rc = dev_alloc(&kn_, (size_t)kAttnKvHeads * HD, "alloc kn");
    if (!rc) rc = dev_alloc(&qdense_, (size_t)kAttnHeads * HD, "alloc q dense");
    if (!rc) rc = dev_alloc(&rope_tbl_, (size_t)ctx * kAttnRot, "alloc rope table");
    if (!rc) rc = dev_alloc(&step_, 2, "alloc step");
    if (!rc) rc = dev_alloc(&page_table_, 1, "alloc page table");
    if (!rc) rc = ck(cudaMemsetAsync(page_table_, 0, sizeof(int32_t), s), "zero page table");
    if (!rc) rc = dev_alloc(&ids_, (size_t)ctx, "alloc ids");
    if (!rc) rc = dev_alloc(&attn_scratch_, (size_t)attn_kernels::qsa_scratch_floats(ctx, kPadHeads), "alloc attention scratch");
    if (!rc) rc = dev_alloc(&opad_, (size_t)kPadHeads * HD, "alloc opad");
    if (!rc) rc = dev_alloc(&attn_, (size_t)kAttnHeads * HD, "alloc attn");
    if (!rc) rc = dev_alloc(&sg_, (size_t)kAttnHeads * HD, "alloc q dense / sigmoid gate");
    if (!rc) rc = dev_alloc(&bits_, (size_t)kAttnHeads * 2 * HD, "alloc bf16 bits");
    if (!rc) {
        std::vector<int32_t> iota((size_t)ctx);
        for (int i = 0; i < ctx; ++i) iota[(size_t)i] = i;
        rc = ck(cudaMemcpyAsync(ids_, iota.data(), sizeof(int32_t) * (size_t)ctx, cudaMemcpyHostToDevice, s), "ids");
        if (!rc) rc = ck(cudaStreamSynchronize(s), "ids sync");
    }
    // Qwen3_5MoeTextRotaryEmbedding: inv_freq = 1.0 / (rope_theta ** (arange(0, rot, 2, float) / rot)) and
    // freqs = float(pos) * inv_freq in float32, cos/sin of those f32 angles, then cos.to(x.dtype): the table holds the
    // bf16 values, [pos][half][cos, sin], built on the host with the same f32 operations (cos/sin correctly rounded).
    // mrope_interleaved (config) with mrope_section = [11, 11, 10] assigns dims [0,11) to video-time, [11,22) to height,
    // [22,32) to width; for text tokens all three positional coordinates equal pos, so the interleaved application gives
    // cos(pos·inv_freq[i]) and sin(pos·inv_freq[i]) for every i — identical to plain NEOX rope over rot=64 dims.
    if (!rc) {
        const int half = kAttnRot / 2;
        std::vector<float> tbl((size_t)ctx * kAttnRot);
        std::vector<float> inv_freq((size_t)half);
        for (int i = 0; i < half; ++i) inv_freq[(size_t)i] = 1.0f / std::pow(kAttnRopeTheta, (float)(2 * i) / (float)kAttnRot);
        auto bf16 = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u;
                                  float o; std::memcpy(&o, &u, 4); return o; };
        for (int p = 0; p < ctx; ++p)
            for (int i = 0; i < half; ++i) {
                const float a = (float)p * inv_freq[(size_t)i];
                tbl[((size_t)p * half + i) * 2] = bf16((float)std::cos((double)a));
                tbl[((size_t)p * half + i) * 2 + 1] = bf16((float)std::sin((double)a));
            }
        rc = ck(cudaMemcpyAsync(rope_tbl_, tbl.data(), sizeof(float) * tbl.size(), cudaMemcpyHostToDevice, s), "rope table");
        if (!rc) rc = ck(cudaStreamSynchronize(s), "rope table sync");
    }
    if (!rc) rc = ck(cudaMemsetAsync(qpad_, 0, (size_t)kPadHeads * HD * sizeof(float), s), "zero qpad");
    if (!rc) rc = ck(cudaStreamSynchronize(s), "init sync");
    if (rc) { release(); return rc; }
    ctx_ = ctx;
    return 0;
}

void AttnWorkspace::release() {
    float** fs[] = {&qfull_, &qpad_, &gate_, &kraw_, &vraw_, &qn_, &qdense_, &kn_, &rope_tbl_, &attn_scratch_, &opad_, &attn_, &sg_};
    for (float** p : fs) { if (*p) cudaFree(*p); *p = nullptr; }
    int32_t** is[] = {&step_, &page_table_, &ids_};
    for (int32_t** p : is) { if (*p) cudaFree(*p); *p = nullptr; }
    if (bits_) cudaFree(bits_);
    bits_ = nullptr;
    ctx_ = 0;
}

long long AttnWorkspace::q_pad_elems() const { return (long long)kPadHeads * HD; }

int AttnWorkspace::project(const AttnLayerWeights& w, const float* x, cudaStream_t s) {
    if (!ctx_) return fail("project: workspace not initialised");
    if (!w.valid() || !x) return fail("project: null weight or input");
    int rc = ck(kg::bf16_gemv_fp32_mmvf(w.q_proj, x, qfull_, (long long)kAttnHeads * 2 * HD, kAttnHidden, s), "q_proj mmvf");
    if (!rc) rc = ck(kg::bf16_gemv_fp32_mmvf(w.k_proj, x, kraw_, (long long)kAttnKvHeads * HD, kAttnHidden, s), "k_proj mmvf");
    if (!rc) rc = ck(kg::bf16_gemv_fp32_mmvf(w.v_proj, x, vraw_, (long long)kAttnKvHeads * HD, kAttnHidden, s), "v_proj mmvf");
    // the three projections are bf16 tensors in HF (output of F.linear on bf16 inputs)
    if (!rc) rc = ck(round_bf16_inplace(qfull_, bits_, (long long)kAttnHeads * 2 * HD, s), "q_proj bf16");
    if (!rc) rc = ck(round_bf16_inplace(kraw_, bits_, (long long)kAttnKvHeads * HD, s), "k_proj bf16");
    if (!rc) rc = ck(round_bf16_inplace(vraw_, bits_, (long long)kAttnKvHeads * HD, s), "v_proj bf16");
    if (rc) return rc;
    // per head the first 256 rows of q_proj are the query, the next 256 the gate: query head h goes to padded row
    // pad_slot(h) (heads of kv group g are contiguous there from row g * G), its gate to row h of gate_.
    {
        const size_t row = (size_t)HD * sizeof(float);
        for (int g = 0; g < kAttnKvHeads; ++g)
            if (int rc = ck(cudaMemcpy2DAsync(qpad_ + (size_t)pad_slot(g * kGroup) * HD, row, qfull_ + (size_t)g * kGroup * 2 * HD,
                                              2 * row, row, kGroup, cudaMemcpyDeviceToDevice, s), "split q")) return rc;
        if (int rc = ck(cudaMemcpy2DAsync(gate_, row, qfull_ + HD, 2 * row, row, kAttnHeads, cudaMemcpyDeviceToDevice, s),
                        "split gate")) return rc;
    }
    return ck(cudaGetLastError(), "split_q_gate");
}

int AttnWorkspace::qk_norm_rope(const AttnLayerWeights& w, int pos, cudaStream_t s) {
    if (!ctx_) return fail("qk_norm_rope: workspace not initialised");
    if (!w.valid()) return fail("qk_norm_rope: null weight");
    if (pos < 0 || pos >= ctx_) return fail("qk_norm_rope: pos outside the context");
    // the step's position for the rope kernel and its attended-cell count for the attention kernel
    {
        const int32_t step[2] = {pos, pos + 1};
        if (int rc = ck(cudaMemcpyAsync(step_, step, sizeof(step), cudaMemcpyHostToDevice, s), "step")) return rc;
    }
    int rc = ck(cudaGetLastError(), "set_step");
    // (1+w) RMSNorm per head row; the padding rows of qpad are zero and normalise to zero.
    if (!rc) rc = ck(kg::rms_norm_weighted(qpad_, w.q_norm_1pw, qn_, kPadHeads, HD, kAttnNormEps, s), "q_norm");
    if (!rc) rc = ck(kg::rms_norm_weighted(kraw_, w.k_norm_1pw, kn_, kAttnKvHeads, HD, kAttnNormEps, s), "k_norm");
    // q_norm / k_norm return bf16 tensors in HF (RMSNorm output cast to input dtype)
    if (!rc) rc = ck(round_bf16_inplace(qn_, bits_, (long long)kPadHeads * HD, s), "q_norm bf16");
    if (!rc) rc = ck(round_bf16_inplace(kn_, bits_, (long long)kAttnKvHeads * HD, s), "k_norm bf16");
    // NEOX rope on dims [0, 64) of each head as apply_rotary_pos_emb does it on bf16 tensors: q_rot * cos and
    // rotate_half(q_rot) * sin are each rounded to bf16 before their bf16 sum (rope_tbl_ holds bf16 cos/sin)
    if (!rc) rc = ck(rope_neox_bf16(qn_, rope_tbl_, step_, kPadHeads, HD, kAttnRot, s), "q rope");
    if (!rc) rc = ck(rope_neox_bf16(kn_, rope_tbl_, step_, kAttnKvHeads, HD, kAttnRot, s), "k rope");
    return rc;
}

int AttnWorkspace::alloc_cache(AttnKvCache* c) const {
    if (!c || !ctx_) return fail("alloc_cache: no cache or workspace not initialised");
    int dev = -1;
    int rc = ck(cudaGetDevice(&dev), "cudaGetDevice");
    if (rc) return rc;
    if (dev != device_) return fail("alloc_cache: current device is not the workspace's device");
    free_cache(c);
    const size_t elems = (size_t)kAttnKvHeads * ctx_ * HD;
    rc = dev_alloc(&c->k, elems, "alloc k cache");
    if (!rc) rc = dev_alloc(&c->v, elems, "alloc v cache");
    if (rc) { free_cache(c); return rc; }
    c->ctx = ctx_;
    c->device = device_;
    return 0;
}

void AttnWorkspace::free_cache(AttnKvCache* c) {
    if (!c) return;
    if (c->k) cudaFree(c->k);
    if (c->v) cudaFree(c->v);
    c->k = c->v = nullptr;
    c->ctx = 0;
    c->device = -1;
}

int AttnWorkspace::kv_append(AttnKvCache& c, int pos, cudaStream_t s) {
    if (!ctx_) return fail("kv_append: workspace not initialised");
    if (!c.k || !c.v || c.ctx != ctx_ || c.device != device_) return fail("kv_append: cache does not belong to this workspace");
    if (pos < 0 || pos >= ctx_) return fail("kv_append: pos outside the context");
    const int64_t pool_rows = (int64_t)kAttnKvHeads * ctx_;
    int rc = qsa_step::kv_append_step(kn_, c.k, page_table_, 1, pos, kAttnKvHeads, HD, ctx_, pool_rows, s);
    if (rc) return rc < 0 ? fail("kv_append: k rejected") : ck((cudaError_t)rc, "k append");
    rc = qsa_step::kv_append_step(vraw_, c.v, page_table_, 1, pos, kAttnKvHeads, HD, ctx_, pool_rows, s);
    if (rc) return rc < 0 ? fail("kv_append: v rejected") : ck((cudaError_t)rc, "v append");
    return 0;
}

// Dense attention of the step: qsa_attend with the identity selection while it takes that many cells, the chunked pair above.
int AttnWorkspace::attend(const AttnKvCache& c, int pos, cudaStream_t s) {
    return pos + 1 <= qsa_step::kMaxWidth ? attend_dense(c, pos, s) : attend_chunked(c, pos, s);
}

// qsa_attend_kernel (qsa_attend_step): one block per query head h, which reads kv head h / (16 / 2) = h / 8; the selection is
// ids_[0..pos], the identity over the cells written so far, so every cell is attended densely; scale 1/16 = 1/sqrt(256);
// f32 scores, softmax and value sums straight into attn_ [16][256].
int AttnWorkspace::attend_dense(const AttnKvCache& c, int pos, cudaStream_t s) {
    if (!ctx_) return fail("attend_dense: workspace not initialised");
    if (!c.k || !c.v || c.ctx != ctx_ || c.device != device_) return fail("attend_dense: cache does not belong to this workspace");
    if (pos < 0 || pos >= ctx_) return fail("attend_dense: pos outside the context");
    if (pos + 1 > qsa_step::kMaxWidth) return fail("attend_dense: more cells than qsa_attend selects");
    // qsa_attend_step's q parameter requires heads in linear order (head h at row h, 0..15 contiguous);
    // qn_ stores heads in the padded attention-kernel order (group g's 8 heads at rows g*12..g*12+7).
    // Copy each kv group's 8 query heads from their padded positions into contiguous rows of qdense_.
    for (int g = 0; g < kAttnKvHeads; ++g)
        if (int r = ck(cudaMemcpyAsync(qdense_ + (size_t)g * kGroup * HD, qn_ + (size_t)pad_slot(g * kGroup) * HD,
                                       sizeof(float) * (size_t)kGroup * HD, cudaMemcpyDeviceToDevice, s), "dense q")) return r;
    const int64_t pool_rows = (int64_t)kAttnKvHeads * ctx_;
    const int rc = qsa_step::qsa_attend_step(qdense_, c.k, c.v, page_table_, 1, ids_, pos + 1, kAttnHeads, kAttnKvHeads, HD, ctx_,
                                             pool_rows, kAttnScale, attn_, s);
    if (rc) return rc < 0 ? fail("attend_dense: attention rejected") : ck((cudaError_t)rc, "qsa_attend");
    return 0;
}

// attend_chunked is used by forward() when pos + 1 > qsa_step::kMaxWidth: same dense attention over all 0..pos cells,
// any context length, via the split-K chunk kernel (attn_chunk_kernel) and merge kernel (attn_merge_kernel).
// GQA decode attention through the ported attn_chunk_kernel + attn_merge_kernel (qsa_decode_attn_step): 16 query heads over
// 2 kv heads in the kernel's [2 * 12][256] padded order, scale 1/16 applied inside, every cell 0..pos attended (ids_ is the
// identity, step_[1] = pos + 1), f32 scores, softmax and value sums.
int AttnWorkspace::attend_chunked(const AttnKvCache& c, int pos, cudaStream_t s) {
    if (!ctx_) return fail("attend_chunked: workspace not initialised");
    if (!c.k || !c.v || c.ctx != ctx_ || c.device != device_) return fail("attend_chunked: cache does not belong to this workspace");
    if (pos < 0 || pos >= ctx_) return fail("attend_chunked: pos outside the context");
    attn_kernels::QsaAttnPools pools;
    pools.k = c.k;
    pools.v = c.v;
    pools.n_kv = kAttnKvHeads;
    pools.page_size = ctx_;
    pools.n_cells = ctx_;
    pools.q8 = false;
    const attn_kernels::QsaArgs a = pools.per_call(qn_, ids_, step_ + 1, attn_scratch_, opad_, 1, pos + 1, kAttnScale);
    const int rc = attn_kernels::qsa_decode_attn_step(a, s);
    if (rc) return rc < 0 ? fail("attend_chunked: attention rejected") : ck((cudaError_t)rc, "attention");
    // query head h's output from its padded row: the heads of kv group g are contiguous from row g * G
    for (int g = 0; g < kAttnKvHeads; ++g)
        if (int r = ck(cudaMemcpyAsync(attn_ + (size_t)g * kGroup * HD, opad_ + (size_t)pad_slot(g * kGroup) * HD,
                                       sizeof(float) * (size_t)kGroup * HD, cudaMemcpyDeviceToDevice, s), "gather heads")) return r;
    return 0;
}

int AttnWorkspace::gate_out_proj(const AttnLayerWeights& w, float* y, cudaStream_t s) {
    if (!ctx_) return fail("gate_out_proj: workspace not initialised");
    if (!w.valid() || !y) return fail("gate_out_proj: null weight or output");
    const int64_t n = (int64_t)kAttnHeads * HD;
    // attn_output is bf16 in HF (f32 SDPA output cast to bf16)
    if (int r = ck(round_bf16_inplace(attn_, bits_, n, s), "attention output bf16")) return r;
    // attn_output * torch.sigmoid(gate): gate is bf16, sigmoid(bf16) is bf16, product is bf16
    if (int r = ck(fill_f32(sg_, 1.0f, (int)n, s), "ones")) return r;
    const int rc = qsa_step::qsa_gate_apply_f32(sg_, gate_, n, s);
    if (rc) return rc < 0 ? fail("gate_out_proj: gate rejected") : ck((cudaError_t)rc, "gate apply");
    if (int r = ck(round_bf16_inplace(sg_, bits_, n, s), "sigmoid gate bf16")) return r;
    if (int r = ck(mul_bf16(attn_, sg_, (int)n, s), "gated attention bf16")) return r;
    // the o_proj input is bf16 in HF (F.linear casts input to weight dtype)
    if (int r = ck(round_bf16_inplace(attn_, bits_, n, s), "o_proj input bf16")) return r;
    if (int r = ck(kg::bf16_gemv_fp32_mmvf(w.o_proj, attn_, y, kAttnHidden, n, s), "o_proj mmvf")) return r;
    // o_proj output is bf16 in HF
    return ck(round_bf16_inplace(y, bits_, kAttnHidden, s), "o_proj bf16");
}

int AttnWorkspace::forward(const AttnLayerWeights& w, AttnKvCache& c, const float* x, float* y, int pos, cudaStream_t s) {
    if (x == y) return fail("forward: y aliases x");
    int dev = -1;
    int rc = ck(cudaGetDevice(&dev), "cudaGetDevice");
    if (rc) return rc;
    if (dev != device_) return fail("forward: current device is not the workspace's device");
    if ((rc = project(w, x, s))) return rc;
    if ((rc = qk_norm_rope(w, pos, s))) return rc;
    if ((rc = kv_append(c, pos, s))) return rc;
    if ((rc = attend(c, pos, s))) return rc;
    return gate_out_proj(w, y, s);
}

int AttnWorkspace::forward_residual(const AttnLayerWeights& w, AttnKvCache& c, const float* x, float* h, float* y, int pos,
                                    cudaStream_t s) {
    if (!h) return fail("forward_residual: null residual");
    if (y == h || x == h) return fail("forward_residual: residual aliases the input or the mixer output");
    if (int rc = forward(w, c, x, y, pos, s)) return rc;
    // the decoder layer's hidden_states = residual + self_attn(...): add_kernel, h[i] += y[i]
    return ck(kg::add_inplace(h, y, kAttnHidden, s), "residual add");
}

}  // namespace qwen35
}  // namespace baloon

#ifdef QWEN35_ATTN_SELFTEST
#include <algorithm>
// Self-test of this part on the device: every sentence of the part's scope is checked against a double-precision host
// reference of the HF semantics, stage by stage, over 130 positions (three 64-cell chunks), and forward() must equal the stages.
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace baloon::qwen35;
using baloon::qwen35::pad_slot;

uint16_t to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
double from_bf16(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
double from_f16(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((double)(m | 1024), e - 25);
    return (h >> 15) ? -v : v;
}
struct Mat { std::vector<uint16_t> bits; std::vector<double> val; long long rows, cols; };
Mat make(long long r, long long c, float scale, std::mt19937& g) {
    std::uniform_real_distribution<float> u(-scale, scale);
    Mat m{std::vector<uint16_t>(r * c), std::vector<double>(r * c), r, c};
    for (long long i = 0; i < r * c; ++i) { m.bits[i] = to_bf16(u(g)); m.val[i] = from_bf16(m.bits[i]); }
    return m;
}
std::vector<double> gemv(const Mat& m, const std::vector<double>& x) {
    std::vector<double> y(m.rows, 0.0);
    for (long long r = 0; r < m.rows; ++r) { double a = 0; for (long long c = 0; c < m.cols; ++c) a += m.val[r * m.cols + c] * x[c]; y[r] = a; }
    return y;
}
template <class T> T* up(const std::vector<T>& h) { T* d = nullptr; cudaMalloc((void**)&d, h.size() * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
template <class T> std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h; }
double rel(const std::vector<double>& got, const std::vector<double>& ref) {
    double e = 0, r = 0;
    for (size_t i = 0; i < ref.size(); ++i) { e += (got[i] - ref[i]) * (got[i] - ref[i]); r += ref[i] * ref[i]; }
    return std::sqrt(e / (r > 1e-30 ? r : 1e-30));
}
int g_fail = 0;
void report(const char* tag, double err, double tol) {
    const bool ok = err <= tol;
    std::printf("%-44s worst rel_l2 %.3e (tol %.0e) %s\n", tag, err, tol, ok ? "ok" : "FAIL");
    if (!ok) g_fail = 1;
}
}  // namespace

int main() {
    // sentence 1: the 10 self_attn layers and their six tensor groups
    int n_attn = 0; bool order_ok = true;
    for (int i = 0; i < 40; ++i) {
        if (is_full_attention_layer(i)) { order_ok = order_ok && i % 4 == 3 && attn_slot(i) == n_attn; ++n_attn; }
        else order_ok = order_ok && attn_slot(i) == -1;
    }
    const AttnTensorSpec q39 = attn_tensor_spec(39, kQProj), o3 = attn_tensor_spec(3, kOProj);
    const bool spec_ok = q39.name == "model.language_model.layers.39.self_attn.q_proj.weight" && q39.rows == 8192 && q39.cols == 2048 &&
                         o3.rows == 2048 && o3.cols == 4096 && attn_tensor_spec(7, kKProj).rows == 512 &&
                         attn_tensor_spec(7, kVProj).rows == 512 && attn_tensor_spec(11, kQNorm).rows == 256 && attn_tensor_spec(11, kKNorm).rows == 256;
    std::printf("S1 self_attn layers %d (3,7,...,39), slots %s, tensor specs %s\n", n_attn, order_ok ? "ok" : "FAIL", spec_ok ? "ok" : "FAIL");
    if (n_attn != 10 || !order_ok || !spec_ok) g_fail = 1;

    const int H = kAttnHidden, NH = kAttnHeads, NKV = kAttnKvHeads, D = kAttnHeadDim, HALF = kAttnRot / 2, CTX = 160, P = 130;
    std::mt19937 g(20261220);
    const Mat Wq = make((long long)NH * 2 * D, H, 0.03f, g), Wk = make((long long)NKV * D, H, 0.03f, g),
              Wv = make((long long)NKV * D, H, 0.03f, g), Wo = make(H, (long long)NH * D, 0.03f, g);
    std::uniform_real_distribution<float> uw(0.5f, 1.5f);
    std::vector<float> qn1p(D), kn1p(D);
    for (int d = 0; d < D; ++d) { qn1p[d] = uw(g); kn1p[d] = uw(g); }
    AttnLayerWeights w;
    w.q_proj = up(Wq.bits); w.k_proj = up(Wk.bits); w.v_proj = up(Wv.bits); w.o_proj = up(Wo.bits);
    w.q_norm_1pw = up(qn1p); w.k_norm_1pw = up(kn1p);

    cudaStream_t s; cudaStreamCreate(&s);
    AttnWorkspace ws; AttnKvCache cache;
    if (ws.init(CTX, s) || ws.alloc_cache(&cache)) { std::printf("init FAIL\n"); return 1; }
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc((void**)&dx, H * sizeof(float)); cudaMalloc((void**)&dy, H * sizeof(float));

    std::vector<std::vector<float>> xs(P);
    std::vector<double> Kc((size_t)P * NKV * D), Vc((size_t)P * NKV * D);
    std::normal_distribution<float> nx(0.f, 1.f);
    double e2 = 0, e3 = 0, e4 = 0, e5 = 0, e5c = 0, e6 = 0; bool pad_zero = true, stage_rc = true;
    std::vector<float> y_last;
    auto norm_rope = [&](double* r, const std::vector<float>& w1p, int pos) {
        double ms = 0; for (int d = 0; d < D; ++d) ms += r[d] * r[d];
        const double inv = 1.0 / std::sqrt(ms / D + kAttnNormEps);
        for (int d = 0; d < D; ++d) r[d] *= inv * w1p[d];
        for (int i = 0; i < HALF; ++i) {
            const double ang = pos * std::pow((double)kAttnRopeTheta, -2.0 * i / kAttnRot), c = std::cos(ang), sn = std::sin(ang);
            const double a = r[i], b = r[i + HALF];
            r[i] = a * c - b * sn; r[i + HALF] = a * sn + b * c;
        }
    };
    for (int pos = 0; pos < P; ++pos) {
        std::vector<float>& x = xs[pos]; x.resize(H);
        std::vector<double> xd(H);
        for (int i = 0; i < H; ++i) { x[i] = nx(g); xd[i] = x[i]; }
        cudaMemcpy(dx, x.data(), H * sizeof(float), cudaMemcpyHostToDevice);
        // host reference
        const std::vector<double> qf = gemv(Wq, xd), kf = gemv(Wk, xd), vf = gemv(Wv, xd);
        std::vector<double> qr(NH * D), gr(NH * D), kr(kf), qraw(NH * D);
        for (int h = 0; h < NH; ++h) for (int d = 0; d < D; ++d) { qr[h * D + d] = qf[h * 2 * D + d]; gr[h * D + d] = qf[h * 2 * D + D + d]; }
        qraw = qr;
        for (int h = 0; h < NH; ++h) norm_rope(&qr[h * D], qn1p, pos);
        for (int h = 0; h < NKV; ++h) norm_rope(&kr[h * D], kn1p, pos);
        std::copy(kr.begin(), kr.end(), Kc.begin() + (size_t)pos * NKV * D);
        std::copy(vf.begin(), vf.end(), Vc.begin() + (size_t)pos * NKV * D);
        std::vector<double> o(NH * D, 0.0);
        for (int h = 0; h < NH; ++h) {
            const int kv = h / (NH / NKV);
            std::vector<double> sc(pos + 1); double m = -1e300;
            for (int c = 0; c <= pos; ++c) {
                double a = 0; for (int d = 0; d < D; ++d) a += qr[h * D + d] * Kc[((size_t)c * NKV + kv) * D + d];
                sc[c] = a * kAttnScale; m = std::max(m, sc[c]);
            }
            double l = 0; for (int c = 0; c <= pos; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
            for (int c = 0; c <= pos; ++c) for (int d = 0; d < D; ++d) o[h * D + d] += sc[c] / l * Vc[((size_t)c * NKV + kv) * D + d];
        }
        std::vector<double> og(o);
        for (int i = 0; i < NH * D; ++i) og[i] *= 1.0 / (1.0 + std::exp(-gr[i]));
        const std::vector<double> yr = gemv(Wo, og);
        // device, stage by stage
        auto unpad = [&](const float* dev) {
            const std::vector<float> p = down(dev, (size_t)NKV * 12 * D);
            std::vector<double> u(NH * D);
            for (int h = 0; h < NH; ++h) for (int d = 0; d < D; ++d) u[h * D + d] = p[(size_t)pad_slot(h) * D + d];
            std::vector<bool> used(NKV * 12, false); for (int h = 0; h < NH; ++h) used[pad_slot(h)] = true;
            for (int r = 0; r < NKV * 12; ++r) if (!used[r]) for (int d = 0; d < D; ++d) if (p[(size_t)r * D + d] != 0.f) pad_zero = false;
            return u;
        };
        auto todbl = [](const std::vector<float>& f) { return std::vector<double>(f.begin(), f.end()); };
        stage_rc = stage_rc && ws.project(w, dx, s) == 0; cudaStreamSynchronize(s);
        e2 = std::max({e2, rel(unpad(ws.q_proj_heads()), qraw), rel(todbl(down(ws.gate(), NH * D)), gr),
                       rel(todbl(down(ws.k_proj_heads(), NKV * D)), kf),
                       rel(todbl(down(ws.v(), NKV * D)), vf)});
        stage_rc = stage_rc && ws.qk_norm_rope(w, pos, s) == 0; cudaStreamSynchronize(s);
        e3 = std::max({e3, rel(unpad(ws.q()), qr), rel(todbl(down(ws.k(), NKV * D)), kr)});
        stage_rc = stage_rc && ws.kv_append(cache, pos, s) == 0; cudaStreamSynchronize(s);
        {
            std::vector<double> kg(NKV * D), vg(NKV * D);
            for (int h = 0; h < NKV; ++h) {
                const std::vector<uint16_t> kb = down(cache.k + ((size_t)h * CTX + pos) * D, D), vb = down(cache.v + ((size_t)h * CTX + pos) * D, D);
                for (int d = 0; d < D; ++d) { kg[h * D + d] = from_f16(kb[d]); vg[h * D + d] = from_f16(vb[d]); }
            }
            e4 = std::max({e4, rel(kg, kr), rel(vg, vf)});
        }
        stage_rc = stage_rc && ws.attend_chunked(cache, pos, s) == 0; cudaStreamSynchronize(s);
        e5c = std::max(e5c, rel(todbl(down(ws.attn(), NH * D)), o));
        stage_rc = stage_rc && ws.attend(cache, pos, s) == 0; cudaStreamSynchronize(s);
        e5 = std::max(e5, rel(todbl(down(ws.attn(), NH * D)), o));
        stage_rc = stage_rc && ws.gate_out_proj(w, dy, s) == 0; cudaStreamSynchronize(s);
        y_last = down(dy, H);
        e6 = std::max(e6, rel(todbl(y_last), yr));
    }
    if (!stage_rc) { std::printf("a stage returned an error\n"); g_fail = 1; }
    // S2 tolerance 1e-5: f32 mmvf output has bf16-rounded weights, tiny rounding vs host double.
    report("S2 mmvf q_proj/gate, k_proj, v_proj", e2, 1e-5);
    // S3 tolerance 1e-4: bf16 rounding of q/k before and after the rope; rope angles computed in f32 on both sides.
    report("S3 (1+w) RMSNorm + NEOX rope 64 dims, theta 1e7", e3, 1e-4);
    std::printf("S3 padding query rows stay zero %s\n", pad_zero ? "ok" : "FAIL"); if (!pad_zero) g_fail = 1;
    report("S4 kv_append fp16 cache cell pos", e4, 1e-3);
    report("S5 qsa_attend identity selection, 1/16, 0..pos", e5, 2e-3);
    report("S5 chunked attention (beyond qsa_attend width)", e5c, 2e-3);
    {
        const bool wide_refused = ws.attend_dense(cache, baloon::qsa_step::kMaxWidth, s) == -1;
        std::printf("S5 attend_dense refuses pos + 1 > kMaxWidth %s\n", wide_refused ? "ok" : "FAIL");
        if (!wide_refused) g_fail = 1;
    }
    report("S6 sigmoid(gate) then o_proj", e6, 2e-3);

    // forward() is the same chain: a fresh workspace and cache over the same inputs must give the same y bit for bit.
    AttnWorkspace ws2; AttnKvCache c2;
    bool fwd_ok = ws2.init(CTX, s) == 0 && ws2.alloc_cache(&c2) == 0;
    for (int pos = 0; pos < P && fwd_ok; ++pos) {
        cudaMemcpy(dx, xs[pos].data(), H * sizeof(float), cudaMemcpyHostToDevice);
        fwd_ok = ws2.forward(w, c2, dx, dy, pos, s) == 0;
    }
    cudaStreamSynchronize(s);
    const bool same = fwd_ok && down(dy, H) == y_last;
    const bool refuses = ws2.forward(w, c2, dx, dx, 0, s) == -1 && ws2.forward(w, c2, dx, dy, CTX, s) == -1;
    std::printf("forward() equals the stages bit for bit %s; refuses aliasing / pos >= ctx %s\n", same ? "ok" : "FAIL", refuses ? "ok" : "FAIL");
    if (!same || !refuses) g_fail = 1;

    // S7 the residual add: forward_residual() over a third fresh workspace leaves h = h0 + y, where y is forward()'s output
    // (bit-identical chain) and the sum is the f32 add of add_kernel.
    {
        AttnWorkspace ws3; AttnKvCache c3;
        bool ok = ws3.init(CTX, s) == 0 && ws3.alloc_cache(&c3) == 0;
        std::vector<float> h0(H);
        for (int i = 0; i < H; ++i) h0[i] = nx(g);
        float* dh = up(h0);
        for (int pos = 0; pos < P && ok; ++pos) {
            cudaMemcpy(dh, h0.data(), H * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, xs[pos].data(), H * sizeof(float), cudaMemcpyHostToDevice);
            ok = ws3.forward_residual(w, c3, dx, dh, dy, pos, s) == 0;
        }
        cudaStreamSynchronize(s);
        bool sum_ok = ok;
        if (ok) {
            const std::vector<float> hg = down(dh, H);
            for (int i = 0; i < H && sum_ok; ++i) sum_ok = hg[i] == h0[i] + y_last[i];
        }
        const bool ref3 = ws3.forward_residual(w, c3, dx, dy, dy, 0, s) == -1 && ws3.forward_residual(w, c3, dx, dx, dy, 0, s) == -1 &&
                          ws3.forward_residual(w, c3, dx, nullptr, dy, 0, s) == -1;
        std::printf("S7 o_proj then residual add h += y (add_kernel) %s; refuses aliasing / null residual %s\n",
                    sum_ok ? "ok" : "FAIL", ref3 ? "ok" : "FAIL");
        if (!sum_ok || !ref3) g_fail = 1;
        cudaFree(dh);
        AttnWorkspace::free_cache(&c3);
    }
    AttnWorkspace::free_cache(&cache); AttnWorkspace::free_cache(&c2);
    std::printf("%s\n", g_fail ? "QWEN35_ATTN SELFTEST FAIL" : "QWEN35_ATTN SELFTEST PASS");
    return g_fail;
}
#endif  // QWEN35_ATTN_SELFTEST
