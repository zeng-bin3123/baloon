// generate_model.cu - real-model backend for the hybrid GDN / full-attention / MoE checkpoint (HF safetensors, bf16).
// Uses the ported kernels through the qwen35_gdn, qwen35_attn and qwen35_moe sub-parts, and the ported elementwise
// (rms_norm_weighted, add_inplace) and bf16_gemv_fp32_mmvf launchers from kg_kernels.hpp.
// Weights are loaded through the ported qwen35_weights loader (model_weights.hpp / qwen35_weights.cu).
#include <cuda_runtime.h>
#include "ix_compat.h"
#include "baloon/generate_model.hpp"
#include "baloon/model_weights.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "qwen35_gdn.hpp"
#include "qwen35_attn.hpp"
#include "qwen35_moe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {
using namespace baloon;

constexpr int H = 2048, NL = 40, VOC = 248320, NE = 256, TOPK = 8, MI = 512;
constexpr int NH = 16, NKV = 2, HD = 256;
constexpr float EPS = 1e-6f;

// ============================================================ model state
struct PerDevice {
    int id = 0;
    float* x = nullptr;
    float* xn = nullptr;
    float* mixer_out = nullptr;
    float* moe_out = nullptr;
    qwen35::GdnScratch gdn_sc;
    qwen35::AttnWorkspace attn_ws;
    qwen35::MoeScratch moe_sc;
    cudaStream_t stream = nullptr;
};

struct LayerState {
    int dev = 0;
    bool full_attn = false;
    const float* input_norm = nullptr;
    const float* post_norm = nullptr;
    qwen35::GdnWeights gdnw;
    qwen35::GdnState gdn_state;
    qwen35::AttnLayerWeights attnw;
    qwen35::AttnKvCache attn_cache;
};

PerDevice g_devs[8];
LayerState g_L[NL];
int g_ngpu = 1, g_maxctx = 0;
const uint16_t* g_embed = nullptr;
const uint16_t* g_head = nullptr;
const float* g_fnorm = nullptr;
float* g_logits_dev = nullptr;
float* g_sample_ws = nullptr;
int32_t* g_next_dev = nullptr;
qwen35::MoeModel g_moe;
qwen35::ModelWeights g_mw;


void hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

// ============================================================ diagnostics (steps at position >= g_diag_pos)
int g_diag_pos = 1 << 30;
std::string g_diag_line;
std::vector<std::string> g_diag_hidden, g_diag_logits;

double rms_of(const PerDevice& D, const float* p) {
    std::vector<float> h(H);
    CK(cudaStreamSynchronize(D.stream));
    CK(cudaMemcpy(h.data(), p, H * sizeof(float), cudaMemcpyDeviceToHost));
    double ss = 0; for (float v : h) ss += (double)v * v;
    return std::sqrt(ss / H);
}
void diag_add(const char* name, const PerDevice& D, const float* p, int pos) {
    if (pos < g_diag_pos) return;
    char b[64]; snprintf(b, sizeof b, "%s%s:%.6g", g_diag_line.empty() ? "" : " ", name, rms_of(D, p));
    g_diag_line += b;
}
void diag_finish(const PerDevice& D, int pos) {
    if (pos < g_diag_pos) return;
    g_diag_hidden.push_back(g_diag_line); g_diag_line.clear();
    std::vector<float> lg(VOC);
    CK(cudaStreamSynchronize(D.stream));
    CK(cudaMemcpy(lg.data(), g_logits_dev, VOC * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int> id(VOC); for (int i = 0; i < VOC; ++i) id[i] = i;
    std::partial_sort(id.begin(), id.begin() + 8, id.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    std::string line;
    for (int k = 0; k < 8; ++k) { char b[48]; snprintf(b, sizeof b, "%s%d:%.6g", k ? " " : "", id[k], lg[id[k]]); line += b; }
    g_diag_logits.push_back(line);
}

// ============================================================ forward
int g_last_dev = 0;   // the device whose x holds the residual stream after the last layer
int forward_one(int tok, int pos) {
    // embed: bf16 row gather of token TOK, on the device holding embed_tokens
    const int ed = g_mw.embed_device;
    CK(cudaSetDevice(g_devs[ed].id));
    CK(kern::dequant_f32(30, g_embed + (size_t)tok * H, g_devs[ed].x, H, g_devs[ed].stream));
    diag_add("embed", g_devs[ed], g_devs[ed].x, pos);
    int cur = ed;   // the device whose x holds the residual stream

    // the 40 layers in config layer_types order: x += mixer(input_layernorm(x)); x += moe(post_attention_layernorm(x))
    for (int l = 0; l < NL; ++l) {
        LayerState& L = g_L[l];
        const int d = L.dev;   // the device holding layer l's weights
        PerDevice& D = g_devs[d];
        if (d != cur) {
            CK(cudaSetDevice(g_devs[cur].id)); CK(cudaStreamSynchronize(g_devs[cur].stream));
            hop(g_devs[cur].id, g_devs[cur].x, D.id, D.x, H * sizeof(float));
            cur = d;
        }
        CK(cudaSetDevice(D.id));

        CK(kg::rms_norm_weighted(D.x, L.input_norm, D.xn, 1, H, EPS, D.stream));

        if (L.full_attn) {
            int rc = D.attn_ws.forward(L.attnw, L.attn_cache, D.xn, D.mixer_out, pos, D.stream);
            if (rc) { fprintf(stderr, "attn forward layer %d failed: %d\n", l, rc); exit(1); }
        } else {
            int rc = qwen35::gdn_forward(L.gdnw, L.gdn_state, D.gdn_sc, D.xn, D.mixer_out, D.stream);
            if (rc) { fprintf(stderr, "gdn forward layer %d failed: %d\n", l, rc); exit(1); }
        }

        CK(kg::add_inplace(D.x, D.mixer_out, H, D.stream));

        CK(kg::rms_norm_weighted(D.x, L.post_norm, D.xn, 1, H, EPS, D.stream));

        cudaError_t me = qwen35::moe_forward(g_moe, l, D.xn, D.moe_out, &D.moe_sc, D.stream);
        if (me != cudaSuccess) { fprintf(stderr, "moe forward layer %d: %s\n", l, cudaGetErrorString(me)); exit(1); }

        CK(kg::add_inplace(D.x, D.moe_out, H, D.stream));
        if (pos >= g_diag_pos) { char nm[24]; snprintf(nm, sizeof nm, "layer%d.out", l); diag_add(nm, D, D.x, pos); }
    }
    g_last_dev = cur;

    // final norm, lm_head over VOC and greedy argmax on head_device, where final_norm and lm_head live
    const int hd = g_mw.head_device;
    PerDevice& DL = g_devs[hd];
    if (g_last_dev != hd) {
        CK(cudaSetDevice(g_devs[g_last_dev].id)); CK(cudaStreamSynchronize(g_devs[g_last_dev].stream));
        hop(g_devs[g_last_dev].id, g_devs[g_last_dev].x, DL.id, DL.x, H * sizeof(float));
    }
    CK(cudaSetDevice(DL.id));
    CK(kg::rms_norm_weighted(DL.x, g_fnorm, DL.xn, 1, H, EPS, DL.stream));
    diag_add("norm.out", DL, DL.xn, pos);
    CK(kg::f32_to_bf16_bulk(DL.xn, (uint16_t*)g_sample_ws, H, DL.stream));
    CK(kg::bf16_gemv((uint16_t*)g_sample_ws, g_head, g_logits_dev, H, VOC, DL.stream));

    diag_finish(DL, pos);
    kern::SamplerParams sp;
    sp.temperature = 0.f;
    sp.repeat_penalty = 1.f;
    sp.presence_penalty = 0.f;
    sp.frequency_penalty = 0.f;
    sp.last_n = 0;
    CK(kern::sample_tokens(g_logits_dev, 1, VOC, nullptr, 0, nullptr, sp, 0, 0, g_sample_ws, g_next_dev, DL.stream));
    int32_t next = 0;
    CK(cudaMemcpyAsync(&next, g_next_dev, sizeof next, cudaMemcpyDeviceToHost, DL.stream));
    CK(cudaStreamSynchronize(DL.stream));
    return (int)next;
}

void forward_batch(const int* toks, int n, int p0, std::vector<float>* out_logits) {
    int last = -1;
    for (int i = 0; i < n; ++i) last = forward_one(toks[i], p0 + i);
    if (out_logits) {
        out_logits->resize(VOC);
        CK(cudaMemcpy(out_logits->data(), g_logits_dev, VOC * sizeof(float), cudaMemcpyDeviceToHost));
    }
    (void)last;
}

// ============================================================ load through the ported weight loader
void load_model(const std::string& dir, int maxctx) {
    g_maxctx = maxctx;
    qwen35::LoadOptions opt;
    opt.max_devices = 4;
    opt.permute_gdn_value_heads = false;
    opt.verbose = true;
    if (!genmodel::load_text_weights(dir, opt, g_mw)) {
        fprintf(stderr, "generate_model: load_text_weights failed\n");
        exit(2);
    }
    g_ngpu = g_mw.num_devices;

    g_embed = g_mw.embed_tokens;
    g_head = g_mw.lm_head;
    g_fnorm = g_mw.final_norm;

    g_moe.cfg = {NL, H, NE, TOPK, MI, MI};

    for (int g = 0; g < g_ngpu; ++g) {
        PerDevice& D = g_devs[g]; D.id = g;
        CK(cudaSetDevice(g));
        CK(cudaStreamCreate(&D.stream));
        CK(cudaMalloc(&D.x, H * sizeof(float)));
        CK(cudaMalloc(&D.xn, H * sizeof(float)));
        CK(cudaMalloc(&D.mixer_out, H * sizeof(float)));
        CK(cudaMalloc(&D.moe_out, H * sizeof(float)));
        int rc = qwen35::gdn_scratch_alloc(&D.gdn_sc);
        if (rc) { fprintf(stderr, "gdn_scratch_alloc GPU %d: %d\n", g, rc); exit(2); }
        rc = D.attn_ws.init(maxctx, D.stream);
        if (rc) { fprintf(stderr, "attn_ws init GPU %d: %d\n", g, rc); exit(2); }
        cudaError_t me = qwen35::moe_scratch_alloc(g_moe.cfg, &D.moe_sc);
        if (me != cudaSuccess) { fprintf(stderr, "moe_scratch GPU %d: %s\n", g, cudaGetErrorString(me)); exit(2); }
    }

    for (int l = 0; l < NL; ++l) {
        const qwen35::LayerWeights& lw = g_mw.layers[(size_t)l];
        LayerState& L = g_L[l];
        L.dev = lw.device;
        L.full_attn = lw.full_attention;
        CK(cudaSetDevice(L.dev));

        L.input_norm = lw.input_norm;
        L.post_norm = lw.post_norm;

        if (L.full_attn) {
            L.attnw.q_proj = lw.attn.q_proj;
            L.attnw.k_proj = lw.attn.k_proj;
            L.attnw.v_proj = lw.attn.v_proj;
            L.attnw.o_proj = lw.attn.o_proj;
            L.attnw.q_norm_1pw = lw.attn.q_norm;
            L.attnw.k_norm_1pw = lw.attn.k_norm;
            int rc = g_devs[L.dev].attn_ws.alloc_cache(&L.attn_cache);
            if (rc) { fprintf(stderr, "alloc_cache layer %d: %d\n", l, rc); exit(2); }
        } else {
            L.gdnw.in_proj_qkv = lw.gdn.in_proj_qkv;
            L.gdnw.in_proj_z = lw.gdn.in_proj_z;
            L.gdnw.in_proj_a = lw.gdn.in_proj_a;
            L.gdnw.in_proj_b = lw.gdn.in_proj_b;
            L.gdnw.out_proj = lw.gdn.out_proj;
            L.gdnw.conv1d = lw.gdn.conv1d;
            L.gdnw.dt_bias = lw.gdn.dt_bias;
            L.gdnw.a_neg = lw.gdn.ssm_a;
            L.gdnw.norm = lw.gdn.norm;
            int rc = qwen35::gdn_state_alloc(&L.gdn_state);
            if (rc) { fprintf(stderr, "gdn_state_alloc layer %d: %d\n", l, rc); exit(2); }
        }

        qwen35::MoeLayerWeights& mw = g_moe.layers[l];
        mw.router = lw.moe.gate;
        mw.gate_up = lw.moe.gate_up_proj;
        mw.down = lw.moe.down_proj;
        mw.sh_gate = lw.moe.shared_gate_proj;
        mw.sh_up = lw.moe.shared_up_proj;
        mw.sh_down = lw.moe.shared_down_proj;
        mw.sh_scalar_gate = lw.moe.shared_expert_gate;
    }

    CK(cudaSetDevice(g_mw.head_device));
    CK(cudaMalloc(&g_logits_dev, VOC * sizeof(float)));
    CK(cudaMalloc(&g_sample_ws, VOC * sizeof(float)));
    CK(cudaMalloc(&g_next_dev, sizeof(int32_t)));
    for (int g = 0; g < g_ngpu; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
}

void reset_state() {
    for (int l = 0; l < NL; ++l) {
        if (g_L[l].full_attn) {   // a new sequence: zero the layer's K/V cache, [2 * ctx][256] fp16 each
            const qwen35::AttnKvCache& c = g_L[l].attn_cache;
            const size_t bytes = (size_t)2 * c.ctx * 256 * sizeof(uint16_t);
            CK(cudaSetDevice(g_L[l].dev));
            CK(cudaMemsetAsync(c.k, 0, bytes, g_devs[g_L[l].dev].stream));
            CK(cudaMemsetAsync(c.v, 0, bytes, g_devs[g_L[l].dev].stream));
            continue;
        }
        CK(cudaSetDevice(g_L[l].dev));
        int rc = qwen35::gdn_state_reset(g_L[l].gdn_state, g_devs[g_L[l].dev].stream);
        if (rc) { fprintf(stderr, "gdn_state_reset layer %d: %d\n", l, rc); exit(1); }
    }
    for (int g = 0; g < g_ngpu; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
}
}  // namespace

// ============================================================ public API
namespace baloon { namespace genmodel {
void init(const std::string& dir, int maxctx) { ::load_model(dir, maxctx); }
void reset() { ::reset_state(); }
int step(int tok, int pos) { return ::forward_one(tok, pos); }
void batch(const int* toks, int n, int p0, std::vector<float>* logits) { ::forward_batch(toks, n, p0, logits); }
void diag_from(int pos) { ::g_diag_pos = pos; ::g_diag_hidden.clear(); ::g_diag_logits.clear(); ::g_diag_line.clear(); }
const std::vector<std::string>& diag_hidden() { return ::g_diag_hidden; }
const std::vector<std::string>& diag_logits() { return ::g_diag_logits; }
}}

// ============================================================ standalone driver
#ifndef GENERATE_MODEL_NO_MAIN
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
std::vector<int> make_prompt(int n) {
    std::vector<int> t(n); uint32_t s = 12345u;
    for (int i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; t[i] = 1000 + (int)((s >> 8) % 100000u); }
    return t;
}
}
int main(int argc, char** argv) {
    std::string model = "/tmp/model"; int P = 8, G = 256;
    std::vector<int> ids;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            ids.clear();
            for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) ids.push_back(atoi(t));
            P = (int)ids.size();
        }
        else if (!strcmp(argv[i], "--bench")) { }
        else { fprintf(stderr, "usage: generate_model --model DIR [--bench] [--prompt N] [--gen N]\n"); return 2; }
    }
    if (P < 1 || G < 1) { fprintf(stderr, "need prompt >= 1 and gen >= 1\n"); return 2; }
    load_model(model, std::max(P + G + 8, 64));
    reset_state();
    auto t0 = Clock::now();
    int cur = -1;
    for (int i = 0; i < P; ++i) cur = forward_one(ids.empty() ? make_prompt(P)[i] : ids[i], i);
    const double t_pre = since(t0);
    std::vector<int> gen;
    t0 = Clock::now();
    for (int g = 0; g < G; ++g) { gen.push_back(cur); cur = forward_one(cur, P + g); }
    const double t_dec = since(t0);
    printf("prompt:");
    { auto pt = ids.empty() ? make_prompt(P) : ids; for (int v : pt) printf(" %d", v); }
    printf("\n");
    printf("generated:");
    for (int v : gen) printf(" %d", v);
    printf("\n");
    printf("prefill: %.2f tok/s\n", (double)P / t_pre);
    printf("decode: %.2f tok/s\n", (double)G / t_dec);
    return 0;
}
#endif
