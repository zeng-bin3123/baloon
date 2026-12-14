// generate_model.hpp - the model and state structs of the real-model backend (the loader part, src/model/generate_model.cu),
// for the gdn, attn_moe and driver parts. The geometry, LW (per-layer weights), Dev (per-device scratch) and the
// baloon::model entry points are those of model_layers.hpp, included here so every part sees one definition of each;
// this header adds what the loader exposes beyond them:
//   * the checkpoint's text-path tensor groups by name (kTextGroups), resolved against the checkpoint's prefix at load;
//   * the bf16 device buffer of every text-path group as stored in the checkpoint (LayerBf16, g_Lbf, g_embed,
//     g_fnorm_bf16); the (1 + w) folded f32 copies the kernels read stay in LW / g_fnorm;
//   * per-expert slice pointers into mlp.experts.gate_up_proj [NE][2*MI][H] and mlp.experts.down_proj [NE][H][MI];
//   * the per-layer sequence state (GDN f32 recurrent state and conv history, full-attention K/V caches).
#pragma once
#include <cstddef>
#include <cstdint>

#include "baloon/model_layers.hpp"

// ---- text-path tensor groups of the checkpoint ---------------------------------------------------------------------
// "{i}" is the layer index; "model.language_model." is replaced by the prefix found in the checkpoint at load.
enum class GroupKind : uint8_t { Global, AllLayers, LinearLayers, FullLayers };
enum class GroupFold : uint8_t { None, OnePlusW };  // OnePlusW: the zero-centred RMSNorm scale, folded at load
struct TensorGroup {
    const char* name;
    GroupKind kind;
    GroupFold fold;
};
inline constexpr TensorGroup kTextGroups[] = {
    {"model.language_model.embed_tokens.weight", GroupKind::Global, GroupFold::None},
    {"model.language_model.norm.weight", GroupKind::Global, GroupFold::OnePlusW},
    {"lm_head.weight", GroupKind::Global, GroupFold::None},
    {"model.language_model.layers.{i}.input_layernorm.weight", GroupKind::AllLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.post_attention_layernorm.weight", GroupKind::AllLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_z.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_a.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_b.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.out_proj.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.conv1d.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.A_log", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.dt_bias", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.norm.weight", GroupKind::LinearLayers, GroupFold::None},  // stays w
    {"model.language_model.layers.{i}.self_attn.q_proj.weight", GroupKind::FullLayers, GroupFold::None},
    {"model.language_model.layers.{i}.self_attn.k_proj.weight", GroupKind::FullLayers, GroupFold::None},
    {"model.language_model.layers.{i}.self_attn.v_proj.weight", GroupKind::FullLayers, GroupFold::None},
    {"model.language_model.layers.{i}.self_attn.o_proj.weight", GroupKind::FullLayers, GroupFold::None},
    {"model.language_model.layers.{i}.self_attn.q_norm.weight", GroupKind::FullLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.self_attn.k_norm.weight", GroupKind::FullLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.mlp.gate.weight", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.experts.gate_up_proj", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.experts.down_proj", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert_gate.weight", GroupKind::AllLayers, GroupFold::None},
};
inline constexpr int kNumTextGroups = (int)(sizeof(kTextGroups) / sizeof(kTextGroups[0]));
inline constexpr const char* kCanonicalPrefix = "model.language_model.";

// ---- bf16 device buffers of the small per-layer groups, as stored (before any fold) ---------------------------------
// The large groups (projections, experts, router) are bf16 already and live in LW; these are the groups whose kernels
// read an f32 (folded) copy, kept here bf16 as well so every text-path group has its checkpoint bytes on the device.
struct LayerBf16 {
    uint16_t *in_ln = nullptr, *post_ln = nullptr;              // [H]
    uint16_t *qn = nullptr, *kn = nullptr;                      // [HD]           (full-attention layers)
    uint16_t *conv = nullptr, *Alog = nullptr, *dtb = nullptr;  // [QKV*4], [LVH], [LVH] (linear-attention layers)
    uint16_t *gnorm = nullptr;                                  // [LD]           (linear-attention layers)
};
extern LayerBf16 g_Lbf[MDL_NL];
extern uint16_t* g_fnorm_bf16;  // model.language_model.norm.weight [H], on g_D[gpu_of(MDL_NL-1)]
// g_embed (model_layers.hpp): embed_tokens.weight bf16 [VOC][H] on g_D[gpu_of(0)], beside the f32 table g_embed_f32.

// ---- per-expert slices of one layer's expert tensors -----------------------------------------------------------------
// gate_up_proj [NE][2*MI][H]: expert e's gate rows are 0..MI-1 and its up rows MI..2*MI-1 (not interleaved);
// down_proj [NE][H][MI]. All pointers are on g_D[gpu_of(l)].
struct ExpertSlice {
    const uint16_t* gate_up;  // [2*MI][H]
    const uint16_t* gate;     // [MI][H] == gate_up
    const uint16_t* up;       // [MI][H] == gate_up + MI*H
    const uint16_t* down;     // [H][MI]
};
constexpr size_t MDL_EXPERT_GU_ELEMS = (size_t)2 * MDL_MI * MDL_H;
constexpr size_t MDL_EXPERT_DN_ELEMS = (size_t)MDL_H * MDL_MI;
// Throws std::runtime_error when l or e is out of range or the layer is not loaded.
ExpertSlice mdl_expert(int l, int e);

// ---- per-layer sequence state ----------------------------------------------------------------------------------------
// Linear-attention layer: S [LVH][LD][LD] f32 recurrent state, hist [CONV-1][QKV] f32 conv history (both zeroed by
// reset). Full-attention layer: Kc, Vc [maxctx][NKV][HD] f32. Pointers are those of g_L[l], on g_D[gpu_of(l)].
struct LayerState {
    bool full;
    float *S, *hist;  // nullptr on full-attention layers
    float *Kc, *Vc;   // nullptr on linear-attention layers
};
LayerState mdl_state(int l);
constexpr size_t MDL_GDN_STATE_ELEMS = (size_t)MDL_LVH * MDL_LD * MDL_LD;
constexpr size_t MDL_CONV_HIST_ELEMS = (size_t)(MDL_CONV - 1) * MDL_QKV;
inline size_t mdl_kv_elems(int maxctx) { return (size_t)maxctx * MDL_NKV * MDL_HD; }

