// qwen35_moe.hpp - the sparse MoE block of the qwen3_5_moe text model (all 40 decoder layers have one).
//   y = sum_{i<8} w_i * down_e_i( silu(gate_e_i x) * up_e_i x )  +  sigmoid(x . shared_expert_gate) * Wd( silu(Wg x) * (Wu x) )
// x is the post_attention_layernorm output of the layer (f32, hidden 2048); y is the block output the driver adds to the residual.
// All weight pointers are DEVICE pointers to the raw BF16 bits of the safetensors groups, in their HF layout:
//   mlp.gate.weight                        [256, 2048]
//   mlp.experts.gate_up_proj               [256, 1024, 2048]   rows 0..511 of [e] are gate, rows 512..1023 are up
//   mlp.experts.down_proj                  [256, 2048, 512]
//   mlp.shared_expert.gate_proj.weight     [512, 2048]
//   mlp.shared_expert.up_proj.weight       [512, 2048]
//   mlp.shared_expert.down_proj.weight     [2048, 512]
//   mlp.shared_expert_gate.weight          [1, 2048]
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace baloon {
namespace qwen35 {

// Geometry of the block, from config.json text_config (hidden_size, num_experts, num_experts_per_tok,
// moe_intermediate_size, shared_expert_intermediate_size, num_hidden_layers).
struct MoeConfig {
    int n_layers = 40;
    int n_embd = 2048;
    int n_expert = 256;
    int n_used = 8;
    int n_ff = 512;          // routed expert intermediate size
    int n_ff_shared = 512;   // shared expert intermediate size
};

// One layer's seven MoE tensor groups (device pointers, BF16 bits).
struct MoeLayerWeights {
    const uint16_t* router = nullptr;          // mlp.gate.weight
    const uint16_t* gate_up = nullptr;         // mlp.experts.gate_up_proj
    const uint16_t* down = nullptr;            // mlp.experts.down_proj
    const uint16_t* sh_gate = nullptr;         // mlp.shared_expert.gate_proj.weight
    const uint16_t* sh_up = nullptr;           // mlp.shared_expert.up_proj.weight
    const uint16_t* sh_down = nullptr;         // mlp.shared_expert.down_proj.weight
    const uint16_t* sh_scalar_gate = nullptr;  // mlp.shared_expert_gate.weight
};

// The block of every layer: layers[l] for l < cfg.n_layers.
struct MoeModel {
    static constexpr int kMaxLayers = 64;
    MoeConfig cfg;
    MoeLayerWeights layers[kMaxLayers];
};

// Element counts of each group for one layer (what the weights part must have loaded).
inline size_t moe_router_elems(const MoeConfig& c) { return (size_t)c.n_expert * c.n_embd; }
inline size_t moe_gate_up_elems(const MoeConfig& c) { return (size_t)c.n_expert * 2 * c.n_ff * c.n_embd; }
inline size_t moe_down_elems(const MoeConfig& c) { return (size_t)c.n_expert * c.n_embd * c.n_ff; }
inline size_t moe_shared_proj_elems(const MoeConfig& c) { return (size_t)c.n_ff_shared * c.n_embd; }

// Expert e's slices of the fused tensors.
inline const uint16_t* moe_expert_gate_up(const MoeConfig& c, const uint16_t* gate_up, int e) {
    return gate_up + (size_t)e * 2 * c.n_ff * c.n_embd;
}
inline const uint16_t* moe_expert_down(const MoeConfig& c, const uint16_t* down, int e) {
    return down + (size_t)e * c.n_embd * c.n_ff;
}

// Working memory of one block evaluation (one token), reused by every layer. Device buffers unless noted.
struct MoeScratch {
    float* logits = nullptr;        // [n_expert]            router logits
    int32_t* ids = nullptr;         // [n_used]              selected experts, router order
    float* weights = nullptr;       // [n_used]              renormalised routing weights
    int32_t* ids_host = nullptr;    // [n_used] pinned host  copy of ids (expert slices are addressed from the host)
    float* logits_host = nullptr;   // [n_expert] pinned host the bf16 router logits, for the implementation's topk on the host
    float* weights_host = nullptr;  // [n_used] pinned host   the implementation's renormalised weights, uploaded to weights
    float* gu = nullptr;            // [2][P*FF]             gate-major FF-stride: gate of expert i at [i*FF], up at [N + i*FF],
                                    //                       N = swiglu_pairs * FF = n_used * FF; swiglu_kernel writes h = silu(gate)*up
    int32_t* swiglu_slot = nullptr; // [swiglu_pairs]        zeros: every pair of the swiglu launch is valid
    int swiglu_pairs = 0;           // ceil(n_used * n_ff / FF), FF = kern::moe_swiglu_ff()
    float* xr = nullptr;            // [n_embd]              the experts' input rounded to bf16 (held as f32)
    uint16_t* bf = nullptr;         // [max(n_embd, n_used*n_ff)] bf16 bits on the way to xr and to the rounded h
    float* parts = nullptr;         // [n_used][n_embd]      down projection of each selected expert
    float* shared = nullptr;        // [n_embd]              gated shared expert output
    void* sh_scratch = nullptr;     // kg::shared_expert scratch
    size_t sh_scratch_bytes = 0;
    // the implementation's bf16 order of evaluation (one allocation, emu, carved into the pointers below)
    float* emu = nullptr;
    float* sp = nullptr;            // [n_used][n_embd]      bf16(bf16(parts[i]) * bf16(weights[i]))
    float* acc[2] = {nullptr, nullptr};  // [n_embd] x 2     the bf16 accumulator index_add_ adds each expert into
    float* sh_g = nullptr;          // [n_ff_shared]         bf16 shared gate_proj output
    float* sh_u = nullptr;          // [n_ff_shared]         bf16 shared up_proj output
    float* sh_h = nullptr;          // [n_ff_shared]         bf16(bf16(silu(sh_g)) * sh_u)
    float* sh_d = nullptr;          // [n_embd]              shared down_proj output
    float* sh_gl = nullptr;         // [1]                   shared_expert_gate logit
    float* one = nullptr;           // [1]                   1.0f, the weight of a single pre-scaled part in moe_combine
    MoeConfig cfg;
};
// Allocates every buffer for cfg (returns the first CUDA error; on error everything allocated so far is freed).
cudaError_t moe_scratch_alloc(const MoeConfig& cfg, MoeScratch* sc);
void moe_scratch_free(MoeScratch* sc);

// Router: logits = mlp.gate.weight . x through the bf16 mmvf (n_expert rows over n_embd), then router_top10 with k = n_used:
// softmax over all n_expert logits, the n_used largest probabilities, renormalised to sum 1. The selection the block uses is
// then the implementation's: torch's CPU topk (nth_element) on the same bf16 logits (torch_topk_route), whose choice among
// tied experts differs from the kernel's lowest-index rule; ids / weights are overwritten with it.
// On return sc->ids / sc->weights hold the selection on the device and sc->ids_host on the host (the stream is synchronised).
cudaError_t moe_route(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s);

// Routed experts (after moe_route): for each selected expert e = ids_host[i], i < n_used,
//   gu[i] = gate_up_proj[e] . x      (mmvf, 2*n_ff rows: rows 0..n_ff-1 gate, rows n_ff..2*n_ff-1 up)
//   gate, up rounded to bf16; gu[i][0..n_ff) = bf16(bf16(silu(gate)) * up): act_fn(gate) is a separate bf16 tensor
//   (silu_bf16 on the gate half, then mul_bf16 with the up half, both in the n_ff-stride layout)
//   parts[i] = down_proj[e] . gu[i][0..n_ff)   (mmvf, n_embd rows over n_ff)
cudaError_t moe_experts(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s);

// Shared expert: shared = sigmoid(x . shared_expert_gate) * Wd( silu(Wg x) * (Wu x) ), the scalar gate taken from the same
// (original) x the projections read, every intermediate rounded to bf16 where the implementation's bf16 tensors are:
// gate_proj / up_proj / down_proj outputs, silu(g), silu(g) * u, the gate logit, its sigmoid and the product.
cudaError_t moe_shared(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s);

// Combination in the implementation's order and precision: acc = 0 (bf16); for the selected experts in ascending expert id,
// acc = bf16(acc + bf16(bf16(parts[i]) * bf16(weights[i]))) (index_add_ into a bf16 tensor); then y = bf16(acc + shared).
// Each addition is one moe_combine_kernel launch (k = 1, weight 1.0, shared = acc) followed by a bf16 rounding.
cudaError_t moe_combine(MoeScratch* sc, float* y, cudaStream_t s);

// The whole block of layer `layer` for one token: shared expert, router, routed experts, combination.
// x: [n_embd] device (the post_attention_layernorm output), y: [n_embd] device (may be x: x is not read after the experts).
// The stream is synchronised once (inside moe_route) to read the selected expert ids.
cudaError_t moe_forward(const MoeModel& m, int layer, const float* x, float* y, MoeScratch* sc, cudaStream_t s);

// The configuration is one this block runs (k <= n_expert <= 512, k <= 64 for router/combine, positive sizes).
bool moe_config_valid(const MoeConfig& c);
// Every one of the seven pointers of every layer l < cfg.n_layers is set.
bool moe_model_valid(const MoeModel& m);

}  // namespace qwen35
}  // namespace baloon
