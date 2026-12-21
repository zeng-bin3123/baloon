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
    float* logits = nullptr;  // lm_head output [VOC] — only on the head device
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

// BF16 embedding: out[d] = bf16_to_f32(embed[token * dim + d])
__global__ void bf16_embed(const uint16_t* __restrict__ embed, int token, float* __restrict__ out, int dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) out[d] = __uint_as_float(((uint32_t)embed[(size_t)token * dim + d]) << 16);
}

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
    }
    CKP(cudaSetDevice(g_mw.head_device));
    CKP(cudaMalloc(&g_dev[g_mw.head_device].logits, (size_t)VOC * sizeof(float)));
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

int step(int tok, int pos) {
    // ---- embedding (device 0) --------------------------------------------------------------------------
    const int ed = g_mw.embed_device;
    CKP(cudaSetDevice(ed));
    bf16_embed<<<(H + 255) / 256, 256, 0, g_dev[ed].stream>>>(g_mw.embed_tokens, tok, g_dev[ed].x, H);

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
        CKP(kg::rms_norm_weighted(x, g_mw.layers[l].input_norm, nx, 1, H, EPS, s));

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
        } else {
            // g_mw.layers[l].gdn is qwen35_weights.hpp::GdnWeights — pass directly
            const int rc = qwen35::gdn_forward(g_mw.layers[l].gdn, g_gdn_state[l], g_gdn_scratch[dev], nx, y, s);
            if (rc != 0) { fprintf(stderr, "gdn_forward failed l=%d rc=%d\n", l, rc); exit(1); }
        }

        // residual add: x += y
        CKP(kg::add_inplace(x, y, H, s));

        // post_attention_layernorm
        CKP(kg::rms_norm_weighted(x, g_mw.layers[l].post_norm, nx, 1, H, EPS, s));

        // MoE
        CKP(qwen35::moe_forward(g_moe, l, nx, y, &g_moe_scratch[dev], s));

        // residual add: x += y
        CKP(kg::add_inplace(x, y, H, s));

        prev_dev = dev;
    }

    // ---- final norm + lm_head --------------------------------------------------------------------------
    const int hd = g_mw.head_device;
    CKP(cudaSetDevice(hd));
    cudaStream_t hs = g_dev[hd].stream;
    if (hd != prev_dev)
        cross_device(g_dev[hd].x, hd, g_dev[prev_dev].x, prev_dev, hs, g_dev[prev_dev].stream);

    CKP(kg::rms_norm_weighted(g_dev[hd].x, g_mw.final_norm, g_dev[hd].nx, 1, H, EPS, hs));
    CKP(kg::bf16_gemv_fp32_mmvf(g_mw.lm_head, g_dev[hd].nx, g_dev[hd].logits, VOC, H, hs));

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

