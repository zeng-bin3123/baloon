// generate_model_port.cu - real-model backend that runs the full forward pass through the ported kernels.
// Implements the baloon::genmodel API (init / reset / step / batch) by delegating to the qwen35 components:
//   weights:  qwen35::load_weights (safetensors loader, BF16 device upload, 1+w / -exp(A_log) fixups)
//   GDN:      qwen35::gdn_forward  (conv_silu, l2_norm, gate_softplus, beta_sigmoid, gdn_step_kernel, out_norm)
//   Attn:     qwen35::AttnWorkspace::forward (rope_neox_kernel, kv_append_kernel, attn_chunk/merge, qsa_gate_apply)
//   MoE:      qwen35::moe_forward  (router_top10_kernel, swiglu_kernel, moe_combine_kernel, shared_expert)
//   Norms:    kg::rms_norm_weighted (rms_norm_weighted_kernel)
//   Residual: kg::add_inplace       (add_kernel)
//   BF16 mv:  kg::bf16_gemv_fp32_mmvf (bf16_f32_mmvf_kernel)
// Every kernel launched is a ported kernel; the only inline kernel is the BF16 embedding gather (the ported
// embedding_gather takes float*, but the checkpoint's embed_tokens is BF16).
#include <cuda_runtime.h>
#include "baloon/generate_model.hpp"
#include "qwen35_weights.hpp"
// qwen35_gdn.hpp excluded: its GdnWeights conflicts with qwen35_weights.hpp::GdnWeights.
// Forward-declare the GDN functions we call; they take the qwen35_weights.hpp types.
namespace baloon { namespace qwen35 {
struct GdnState;
struct GdnScratch;
int gdn_state_alloc(GdnState* st);
int gdn_state_reset(const GdnState& st, cudaStream_t s);
void gdn_state_free(GdnState* st);
int gdn_scratch_alloc(GdnScratch* sc);
void gdn_scratch_free(GdnScratch* sc);
int gdn_forward(const GdnWeights& w, const GdnState& st, const GdnScratch& sc,
                const float* x, float* out, cudaStream_t s);
}}  // namespace baloon::qwen35
#include "qwen35_gdn.hpp"
#include "qwen35_attn.hpp"
#include "qwen35_moe.hpp"
#include "qwen35_bf16.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CKP(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {
using namespace baloon;

constexpr int NL = 40;
constexpr int H = 2048;
constexpr int VOC = 248320;
constexpr float EPS = 1e-6f;

// ---- model state -----------------------------------------------------------------------------------------
qwen35::ModelWeights g_mw;
int g_ndev = 0;

// per linear_attention layer: GDN state (conv history + SSM recurrence)
qwen35::GdnState g_gdn_state[NL];
// per-device GDN scratch (shared by layers on the same device)
qwen35::GdnScratch g_gdn_scratch[4];

// per full_attention layer: KV cache and workspace
qwen35::AttnKvCache g_kv[10];
qwen35::AttnWorkspace g_attn_ws[4];   // per device

// MoE model and per-device scratch
qwen35::MoeModel g_moe;
qwen35::MoeScratch g_moe_scratch[4];

// per-device buffers
struct DevBuf {
    float* x  = nullptr;   // hidden state [H]
    float* nx = nullptr;   // normed hidden [H]
    float* y  = nullptr;   // mixer output [H]
    uint16_t* bits = nullptr;  // [H] bf16 bits for the rounding of nx
    float* logits = nullptr;  // lm_head output [VOC] — only on the head device
    uint16_t* logit_bits = nullptr;  // [VOC] bf16 bits for the rounding of the logits — head device only
    cudaStream_t stream = nullptr;
};
DevBuf g_dev[4];

// host logits for greedy argmax
std::vector<float> g_host_logits;

// sampler state (greedy: temperature <= 0)
float* g_sampler_ws = nullptr;        // workspace: n_vocab floats
int32_t* g_sampler_history = nullptr; // dummy history (device)
int32_t* g_sampler_hist_len = nullptr;// device: 0 for greedy (no history)
int32_t* g_sampler_out = nullptr;     // output token (device)

// copy x between devices through host (small: 2048 floats = 8 KiB)
static float g_xfer[H];
void cross_device(float* dst, int dst_dev, const float* src, int src_dev, cudaStream_t dst_s, cudaStream_t src_s) {
    if (dst_dev == src_dev) { CKP(cudaMemcpyAsync(dst, src, H * sizeof(float), cudaMemcpyDeviceToDevice, src_s)); return; }
    CKP(cudaMemcpyAsync(g_xfer, src, H * sizeof(float), cudaMemcpyDeviceToHost, src_s));
    CKP(cudaStreamSynchronize(src_s));
    CKP(cudaSetDevice(dst_dev));
    CKP(cudaMemcpyAsync(dst, g_xfer, H * sizeof(float), cudaMemcpyHostToDevice, dst_s));
}

}  // namespace

namespace baloon { namespace genmodel {

void init(const std::string& dir, int maxctx) {
    // ---- load weights ----------------------------------------------------------------------------------
    qwen35::LoadOptions opt;
    opt.max_devices = 4;
    opt.permute_gdn_value_heads = false;
    opt.verbose = true;
    std::string err;
    if (!qwen35::load_weights(dir, opt, g_mw, err)) {
        fprintf(stderr, "generate_model_port: load_weights failed: %s\n", err.c_str());
        exit(1);
    }
    g_ndev = g_mw.num_devices;
    fprintf(stderr, "generate_model_port: loaded %zu tensors on %d device(s), %zu skipped\n",
            g_mw.tensors_loaded, g_ndev, g_mw.tensors_unloaded);

    // ---- per-device streams and buffers ----------------------------------------------------------------
    for (int d = 0; d < g_ndev; ++d) {
        CKP(cudaSetDevice(d));
        CKP(cudaStreamCreate(&g_dev[d].stream));
        CKP(cudaMalloc(&g_dev[d].x,  H * sizeof(float)));
        CKP(cudaMalloc(&g_dev[d].nx, H * sizeof(float)));
        CKP(cudaMalloc(&g_dev[d].y,  H * sizeof(float)));
        CKP(cudaMalloc(&g_dev[d].bits, H * sizeof(uint16_t)));
    }
    CKP(cudaSetDevice(g_mw.head_device));
    CKP(cudaMalloc(&g_dev[g_mw.head_device].logits, (size_t)VOC * sizeof(float)));
    CKP(cudaMalloc(&g_dev[g_mw.head_device].logit_bits, (size_t)VOC * sizeof(uint16_t)));
    g_host_logits.resize(VOC);

    // ---- GDN state and scratch -------------------------------------------------------------------------
    int gdn_scratch_alloc[4] = {};
    for (int l = 0; l < NL; ++l) {
        if (g_mw.layers[l].full_attention) continue;
        const int dev = g_mw.layers[l].device;
        CKP(cudaSetDevice(dev));
        if (qwen35::gdn_state_alloc(&g_gdn_state[l]) != 0) { fprintf(stderr, "gdn_state_alloc failed l=%d\n", l); exit(1); }
        if (!gdn_scratch_alloc[dev]) {
            if (qwen35::gdn_scratch_alloc(&g_gdn_scratch[dev]) != 0) { fprintf(stderr, "gdn_scratch_alloc failed dev=%d\n", dev); exit(1); }
            gdn_scratch_alloc[dev] = 1;
        }
    }

    // ---- attention workspace and KV caches -------------------------------------------------------------
    int attn_ws_alloc[4] = {};
    for (int l = 0; l < NL; ++l) {
        if (!g_mw.layers[l].full_attention) continue;
        const int dev = g_mw.layers[l].device;
        const int slot = qwen35::attn_slot(l);
        CKP(cudaSetDevice(dev));
        if (!attn_ws_alloc[dev]) {
            if (g_attn_ws[dev].init(maxctx, g_dev[dev].stream) != 0) { fprintf(stderr, "attn init failed dev=%d\n", dev); exit(1); }
            attn_ws_alloc[dev] = 1;
        }
        if (g_attn_ws[dev].alloc_cache(&g_kv[slot]) != 0) { fprintf(stderr, "kv alloc failed slot=%d\n", slot); exit(1); }
    }

    // ---- MoE model and scratch -------------------------------------------------------------------------
    g_moe.cfg.n_layers = NL;
    g_moe.cfg.n_embd = H;
    g_moe.cfg.n_expert = g_mw.cfg.num_experts;             // 256
    g_moe.cfg.n_used = g_mw.cfg.num_experts_per_tok;       // 8
    g_moe.cfg.n_ff = g_mw.cfg.moe_intermediate_size;       // 512
    g_moe.cfg.n_ff_shared = g_mw.cfg.shared_expert_intermediate_size;  // 512
    for (int l = 0; l < NL; ++l) {
        const auto& mw = g_mw.layers[l].moe;
        g_moe.layers[l].router = mw.gate;
        g_moe.layers[l].gate_up = mw.gate_up_proj;
        g_moe.layers[l].down = mw.down_proj;
        g_moe.layers[l].sh_gate = mw.shared_gate_proj;
        g_moe.layers[l].sh_up = mw.shared_up_proj;
        g_moe.layers[l].sh_down = mw.shared_down_proj;
        g_moe.layers[l].sh_scalar_gate = mw.shared_expert_gate;
    }
    for (int d = 0; d < g_ndev; ++d) {
        CKP(cudaSetDevice(d));
        CKP(qwen35::moe_scratch_alloc(g_moe.cfg, &g_moe_scratch[d]));
    }

    // ---- sampler (greedy argmax via the ported sampler kernel) ------------------------------------------------
    CKP(cudaSetDevice(g_mw.head_device));
    CKP(cudaMalloc(&g_sampler_ws, (size_t)VOC * sizeof(float)));
    CKP(cudaMalloc(&g_sampler_history, sizeof(int32_t)));
    CKP(cudaMemset(g_sampler_history, 0, sizeof(int32_t)));
    CKP(cudaMalloc(&g_sampler_hist_len, sizeof(int32_t)));
    CKP(cudaMemset(g_sampler_hist_len, 0, sizeof(int32_t)));       // 0: no history for greedy
    CKP(cudaMalloc(&g_sampler_out, sizeof(int32_t)));

    CKP(cudaSetDevice(0));
    fprintf(stderr, "generate_model_port: init done, %d layers on %d device(s), ctx %d\n", NL, g_ndev, maxctx);
}

void reset() {
    for (int l = 0; l < NL; ++l) {
        if (g_mw.layers[l].full_attention) continue;
        const int dev = g_mw.layers[l].device;
        CKP(cudaSetDevice(dev));
        qwen35::gdn_state_reset(g_gdn_state[l], g_dev[dev].stream);
    }
    // KV caches need no explicit reset: positions start at 0 and old cells are never read.
    for (int d = 0; d < g_ndev; ++d) CKP(cudaStreamSynchronize(g_dev[d].stream));
}

// ---- diagnostics: hidden-state RMS per layer and the largest logits of the steps at position >= g_diag_from -------------
int g_diag_from = 1 << 30;
std::vector<std::string> g_diag_hidden, g_diag_logits;
void diag_from(int pos) { g_diag_from = pos; g_diag_hidden.clear(); g_diag_logits.clear(); }
const std::vector<std::string>& diag_hidden() { return g_diag_hidden; }
const std::vector<std::string>& diag_logits() { return g_diag_logits; }

// "name:rms " of the n_read floats at dev_ptr, the sum of squares divided by n_div (n_div > n_read never; n_div < n_read
// when zero padding rows are read with the values) (synchronises the stream s)
static void diag_rms_n(std::string& line, const char* name, const float* dev_ptr, long long n_read, long long n_div,
                       cudaStream_t s) {
    std::vector<float> h((size_t)n_read);
    CKP(cudaMemcpyAsync(h.data(), dev_ptr, sizeof(float) * (size_t)n_read, cudaMemcpyDeviceToHost, s));
    CKP(cudaStreamSynchronize(s));
    double ss = 0;
    for (float v : h) ss += (double)v * v;
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s%s:%.6g", line.empty() ? "" : " ", name, std::sqrt(ss / (double)n_div));
    line += buf;
}
static void diag_rms(std::string& line, const char* name, const float* dev_ptr, int n, cudaStream_t s) {
    diag_rms_n(line, name, dev_ptr, n, n, s);
}
// "layer<l>.<module>:rms", the implementation's module names, so the judge reads each module beside its own
static void diag_mod(std::string& line, int l, const char* module, const float* dev_ptr, long long n_read, long long n_div,
                     cudaStream_t s) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "layer%d.%s", l, module);
    diag_rms_n(line, nm, dev_ptr, n_read, n_div, s);
}

int step(int tok, int pos) {
    const bool diag = pos >= g_diag_from;
    std::string hid;
    // ---- embedding (device 0) --------------------------------------------------------------------------
    const int ed = g_mw.embed_device;
    CKP(cudaSetDevice(ed));
    // embedding row tok of embed_tokens (BF16) to f32 by the dequant kernel, plain BF16 conversion (type 30)
    CKP(baloon::kern::dequant_f32(30, g_mw.embed_tokens + (size_t)tok * H, g_dev[ed].x, H, g_dev[ed].stream));
    if (diag) diag_rms(hid, "embed", g_dev[ed].x, H, g_dev[ed].stream);

    // ---- 40 layers -------------------------------------------------------------------------------------
    int prev_dev = ed;
    for (int l = 0; l < NL; ++l) {
        const int dev = g_mw.layers[l].device;
        CKP(cudaSetDevice(dev));
        cudaStream_t s = g_dev[dev].stream;

        // transfer hidden state if device changed
        if (dev != prev_dev)
            cross_device(g_dev[dev].x, dev, g_dev[prev_dev].x, prev_dev, s, g_dev[prev_dev].stream);

        float* x  = g_dev[dev].x;
        float* nx = g_dev[dev].nx;
        float* y  = g_dev[dev].y;

        // input_layernorm
        if (diag) diag_mod(hid, l, "input_layernorm.in", x, H, H, s);
        CKP(kg::rms_norm_weighted(x, g_mw.layers[l].input_norm, nx, 1, H, EPS, s));
        // nx passes to the mixer in f32: port runs in f32 like the reference (no intermediate bf16 rounding)
#if 0
        CKP(qwen35::round_bf16_inplace(nx, g_dev[dev].bits, H, s));
#endif
        // restore: nx is bf16 in HF (norm output cast to input dtype); matches layer23.input_layernorm diagnostic
        CKP(qwen35::round_bf16_inplace(nx, g_dev[dev].bits, H, s));
        if (diag) diag_mod(hid, l, "input_layernorm", nx, H, H, s);

        // mixer: GDN or full attention
        if (g_mw.layers[l].full_attention) {
            const int slot = qwen35::attn_slot(l);
            qwen35::AttnLayerWeights aw;
            aw.q_proj = g_mw.layers[l].attn.q_proj;
            aw.k_proj = g_mw.layers[l].attn.k_proj;
            aw.v_proj = g_mw.layers[l].attn.v_proj;
            aw.o_proj = g_mw.layers[l].attn.o_proj;
            aw.q_norm_1pw = g_mw.layers[l].attn.q_norm;
            aw.k_norm_1pw = g_mw.layers[l].attn.k_norm;
            const int rc = g_attn_ws[dev].forward(aw, g_kv[slot], nx, y, pos, s);
            if (rc != 0) { fprintf(stderr, "attn_forward failed l=%d rc=%d\n", l, rc); exit(1); }
            if (diag) {
                const qwen35::AttnWorkspace& a = g_attn_ws[dev];
                const long long hd = qwen35::kAttnHeadDim, nq = (long long)qwen35::kAttnHeads * hd, nk = (long long)qwen35::kAttnKvHeads * hd;
                diag_mod(hid, l, "self_attn.q_proj", a.q_full(), 2 * nq, 2 * nq, s);
                diag_mod(hid, l, "self_attn.q_norm", a.q(), a.q_pad_elems(), nq, s);   // rope keeps each pair's norm
                diag_mod(hid, l, "self_attn.k_proj", a.k_proj_heads(), nk, nk, s);
                diag_mod(hid, l, "self_attn.k_norm", a.k(), nk, nk, s);
                diag_mod(hid, l, "self_attn.v_proj", a.v(), nk, nk, s);
                diag_mod(hid, l, "self_attn.o_proj", y, H, H, s);
                diag_mod(hid, l, "self_attn", y, H, H, s);
            }
        } else {
            // g_mw.layers[l].gdn is qwen35_weights.hpp::GdnWeights — pass directly
            const int rc = qwen35::gdn_forward(g_mw.layers[l].gdn, g_gdn_state[l], g_gdn_scratch[dev], nx, y, s);
            if (rc != 0) { fprintf(stderr, "gdn_forward failed l=%d rc=%d\n", l, rc); exit(1); }
            if (diag) {
                const qwen35::GdnScratch& g = g_gdn_scratch[dev];
                diag_mod(hid, l, "linear_attn.in_proj_qkv", g.qkv, qwen35::kGdnQkvDim, qwen35::kGdnQkvDim, s);
                diag_mod(hid, l, "linear_attn.in_proj_z", g.z, qwen35::kGdnValueDim, qwen35::kGdnValueDim, s);
                diag_mod(hid, l, "linear_attn.in_proj_a", g.a, qwen35::kGdnValueHeads, qwen35::kGdnValueHeads, s);
                diag_mod(hid, l, "linear_attn.in_proj_b", g.b, qwen35::kGdnValueHeads, qwen35::kGdnValueHeads, s);
                diag_mod(hid, l, "linear_attn.norm", g.y, qwen35::kGdnValueDim, qwen35::kGdnValueDim, s);
                diag_mod(hid, l, "linear_attn.out_proj", y, H, H, s);
                diag_mod(hid, l, "linear_attn", y, H, H, s);
            }
        }

        // residual add: x = bf16(x + bf16(y)) — HF's residual stream stays bf16
        CKP(qwen35::round_bf16_inplace(y, g_dev[dev].bits, H, s));
#if 0
        CKP(qwen35::round_bf16_inplace(y, g_dev[dev].bits, H, s));
#endif
        CKP(kg::add_inplace(x, y, H, s));
        CKP(qwen35::round_bf16_inplace(x, g_dev[dev].bits, H, s));
#if 0
        CKP(qwen35::round_bf16_inplace(x, g_dev[dev].bits, H, s));
#endif

        // post_attention_layernorm
        if (diag) diag_mod(hid, l, "post_attention_layernorm.in", x, H, H, s);
        CKP(kg::rms_norm_weighted(x, g_mw.layers[l].post_norm, nx, 1, H, EPS, s));
        // nx is bf16 in HF (norm output cast to input dtype); restore to match HF
#if 0
        CKP(qwen35::round_bf16_inplace(nx, g_dev[dev].bits, H, s));
#endif
        CKP(qwen35::round_bf16_inplace(nx, g_dev[dev].bits, H, s));
        if (diag) diag_mod(hid, l, "post_attention_layernorm", nx, H, H, s);

        // MoE
        CKP(qwen35::moe_forward(g_moe, l, nx, y, &g_moe_scratch[dev], s));
        if (diag) {
            const qwen35::MoeScratch& m = g_moe_scratch[dev];
            diag_mod(hid, l, "mlp.gate", m.logits, m.cfg.n_expert, m.cfg.n_expert, s);
            diag_mod(hid, l, "mlp.shared_expert", m.sh_d, H, H, s);
            diag_mod(hid, l, "mlp.shared_expert_gate", m.sh_gl, 1, 1, s);
            diag_mod(hid, l, "mlp.experts", m.acc[m.cfg.n_used & 1], H, H, s);   // the routed sum, before the shared expert
            diag_mod(hid, l, "mlp", y, H, H, s);
        }

        // residual add: x = bf16(x + bf16(y)) — HF's residual stream stays bf16
        CKP(qwen35::round_bf16_inplace(y, g_dev[dev].bits, H, s));
#if 0
        CKP(qwen35::round_bf16_inplace(y, g_dev[dev].bits, H, s));
#endif
        CKP(kg::add_inplace(x, y, H, s));
        CKP(qwen35::round_bf16_inplace(x, g_dev[dev].bits, H, s));
#if 0
        CKP(qwen35::round_bf16_inplace(x, g_dev[dev].bits, H, s));
#endif
        if (diag) { char nm[24]; std::snprintf(nm, sizeof nm, "layer%d.out", l); diag_rms(hid, nm, x, H, s); }

        prev_dev = dev;
    }

    // ---- final norm + lm_head --------------------------------------------------------------------------
    const int hd = g_mw.head_device;
    CKP(cudaSetDevice(hd));
    cudaStream_t hs = g_dev[hd].stream;
    if (hd != prev_dev)
        cross_device(g_dev[hd].x, hd, g_dev[prev_dev].x, prev_dev, hs, g_dev[prev_dev].stream);

    CKP(kg::rms_norm_weighted(g_dev[hd].x, g_mw.final_norm, g_dev[hd].nx, 1, H, EPS, hs));
#if 0  // replaced below: use bf16_gemv with bf16 input, matching the reference exactly
    // the lm_head input: bf16; bf16_gemv_fp32_mmvf: accumulates w[i,j]*x[j] in f32 (x is bf16-valued)
    CKP(qwen35::round_bf16_inplace(g_dev[hd].nx, g_dev[hd].bits, H, hs));
    CKP(kg::bf16_gemv_fp32_mmvf(g_mw.lm_head, g_dev[hd].nx, g_dev[hd].logits, VOC, H, hs));
    // the implementation's lm_head output is a bf16 tensor and its argmax takes the first of equal values: round the
    // logits to bf16 so equal bf16 logits tie here too (sampler_greedy_kernel's argmax takes the lowest index of a tie)
    CKP(qwen35::round_bf16_inplace(g_dev[hd].logits, g_dev[hd].logit_bits, VOC, hs));
#endif
    // lm_head: f32 norm → bf16 → bf16_gemv → bf16 logits; matches HF's F.linear(bf16) output + bf16 argmax
    CKP(kg::f32_to_bf16_bulk(g_dev[hd].nx, g_dev[hd].bits, H, hs));
    CKP(kg::bf16_gemv(g_dev[hd].bits, g_mw.lm_head, g_dev[hd].logits, H, VOC, hs));
    // logits rounded to bf16: sampler_greedy_kernel's lowest-index tie-break matches HF's bf16 argmax
    CKP(qwen35::round_bf16_inplace(g_dev[hd].logits, g_dev[hd].logit_bits, VOC, hs));
    if (diag) {
        diag_rms(hid, "norm.out", g_dev[hd].nx, H, hs);
        g_diag_hidden.push_back(hid);
        std::vector<float> lg((size_t)VOC);
        CKP(cudaMemcpyAsync(lg.data(), g_dev[hd].logits, sizeof(float) * (size_t)VOC, cudaMemcpyDeviceToHost, hs));
        CKP(cudaStreamSynchronize(hs));
        std::vector<int> idx((size_t)VOC);
        for (int i = 0; i < VOC; ++i) idx[(size_t)i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return lg[(size_t)a] > lg[(size_t)b] || (lg[(size_t)a] == lg[(size_t)b] && a < b); });
        std::string line;
        for (int k = 0; k < 8; ++k) {
            char buf[48];
            std::snprintf(buf, sizeof buf, "%s%d:%.6g", k ? " " : "", idx[(size_t)k], lg[(size_t)idx[(size_t)k]]);
            line += buf;
        }
        g_diag_logits.push_back(line);
    }

    // ---- greedy argmax via the ported sampler kernel (uaa158d17c5) ----------------------------------------
    baloon::kern::SamplerParams sp;
    sp.temperature = 0.f;   // greedy
    CKP(baloon::kern::sample_tokens(g_dev[hd].logits, 1, VOC, g_sampler_history, 1,
                                     g_sampler_hist_len, sp, 0, 0, g_sampler_ws, g_sampler_out, hs));
    int32_t best = 0;
    CKP(cudaMemcpyAsync(&best, g_sampler_out, sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
    CKP(cudaStreamSynchronize(hs));
    return (int)best;
}

void batch(const int* toks, int n, int p0, std::vector<float>* logits) {
    // token-by-token fallback: the ported kernels are built for single-token decode
    for (int i = 0; i < n; ++i) step(toks[i], p0 + i);
    if (logits) {
        const int hd = g_mw.head_device;
        logits->resize(VOC);
        CKP(cudaSetDevice(hd));
        CKP(cudaMemcpy(logits->data(), g_dev[hd].logits, (size_t)VOC * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

}}  // namespace baloon::genmodel

