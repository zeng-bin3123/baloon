// generate_model.hpp - supplementary types and accessors of the real-model backend (src/model/generate_model.cu).
// This header is CUDA-free so it passes the project's standalone header-compilation check; it must not include
// model_layers.hpp (which needs cuda_runtime.h). Files that also need LW / Dev / MDL_* must include model_layers.hpp
// themselves (generate_model.cu includes both; the order does not matter).
//
// What is declared here:
//   * kTextGroups: the 27 text-path tensor groups of the checkpoint, with their kind and fold.
//   * LayerBf16: the bf16 device buffers for the small per-layer norm and GDN groups (beside the f32 folded copies).
//   * ExpertSlice: per-expert slice pointers into mlp.experts.gate_up_proj / down_proj.
//   * LayerState: per-layer sequence state (GDN recurrent / conv / full-attention KV caches).
//   * g_Lbf, g_fnorm_bf16: the new device-side bf16 buffers the other parts may inspect.
//   * Geometry-derived size constants used by generate_model.cu and the other layer-forward files.
//   * mdl_expert / mdl_state: bounds-checked accessors.
#pragma once
#include <cstddef>
#include <cstdint>

// ---- tensor group table ---------------------------------------------------------------------------------------------
// Every text-path tensor group of the checkpoint, in load order. "{i}" is the layer index. kCanonicalPrefix is the
// prefix this table uses; find_prefix() (generate_model.cu) replaces it with the prefix found in the checkpoint.
enum class GroupKind : uint8_t { Global, AllLayers, LinearLayers, FullLayers };
enum class GroupFold : uint8_t {
    None,       // uploaded as stored
    OnePlusW    // the zero-centred RMSNorm scale: f32 copy = bf16(w) + 1; bf16 copy = bf16(w)
};
struct TensorGroup { const char* name; GroupKind kind; GroupFold fold; };
inline constexpr TensorGroup kTextGroups[] = {
    // global (not per-layer)
    {"model.language_model.embed_tokens.weight",          GroupKind::Global,       GroupFold::None    },
    {"model.language_model.norm.weight",                  GroupKind::Global,       GroupFold::OnePlusW},
    {"lm_head.weight",                                    GroupKind::Global,       GroupFold::None    },
    // all 40 layers
    {"model.language_model.layers.{i}.input_layernorm.weight",          GroupKind::AllLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.post_attention_layernorm.weight", GroupKind::AllLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.mlp.gate.weight",                 GroupKind::AllLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.mlp.experts.gate_up_proj",        GroupKind::AllLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.mlp.experts.down_proj",           GroupKind::AllLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight",  GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight",    GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight",  GroupKind::AllLayers, GroupFold::None},
    {"model.language_model.layers.{i}.mlp.shared_expert_gate.weight",       GroupKind::AllLayers, GroupFold::None},
    // linear-attention layers only (30 of 40)
    {"model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_z.weight",   GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_a.weight",   GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.in_proj_b.weight",   GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.out_proj.weight",    GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.conv1d.weight",      GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.A_log",              GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.dt_bias",            GroupKind::LinearLayers, GroupFold::None},
    {"model.language_model.layers.{i}.linear_attn.norm.weight",        GroupKind::LinearLayers, GroupFold::None},  // plain w
    // full-attention layers only (10 of 40)
    {"model.language_model.layers.{i}.self_attn.q_proj.weight",   GroupKind::FullLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.self_attn.k_proj.weight",   GroupKind::FullLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.self_attn.v_proj.weight",   GroupKind::FullLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.self_attn.o_proj.weight",   GroupKind::FullLayers, GroupFold::None    },
    {"model.language_model.layers.{i}.self_attn.q_norm.weight",   GroupKind::FullLayers, GroupFold::OnePlusW},
    {"model.language_model.layers.{i}.self_attn.k_norm.weight",   GroupKind::FullLayers, GroupFold::OnePlusW},
};
inline constexpr int kNumTextGroups = (int)(sizeof(kTextGroups) / sizeof(kTextGroups[0]));
// prefix this table uses; the loader replaces it with the prefix found in the checkpoint (find_prefix)
inline constexpr const char* kCanonicalPrefix = "model.language_model.";

// ---- geometry-derived size constants (consistent with model_layers.hpp's MDL_ values) ------------------------------
// Defined here with literal numbers so this header compiles without cuda_runtime.h. The loader's config.json check
// guarantees that the running model has exactly these dimensions.
//   MDL_MI=512, MDL_H=2048, MDL_LVH=32, MDL_LD=128, MDL_CONV=4, MDL_QKV=8192, MDL_NKV=2, MDL_HD=256
constexpr size_t MDL_EXPERT_GU_ELEMS = (size_t)2 * 512 * 2048;    // 2 * MDL_MI * MDL_H
constexpr size_t MDL_EXPERT_DN_ELEMS = (size_t)2048 * 512;         // MDL_H * MDL_MI
constexpr size_t MDL_GDN_STATE_ELEMS = (size_t)32 * 128 * 128;     // MDL_LVH * MDL_LD * MDL_LD
constexpr size_t MDL_CONV_HIST_ELEMS = (size_t)3 * 8192;            // (MDL_CONV - 1) * MDL_QKV
inline size_t mdl_kv_elems(int maxctx) { return (size_t)maxctx * 2 * 256; }  // MDL_NKV * MDL_HD

// ---- bf16 device buffers of the small per-layer groups, as stored (before any (1+w) fold) -------------------------
// The large groups (q_proj, k_proj, v_proj, o_proj, experts, router, shared expert projections) live in LW (bf16) and
// are not duplicated here. These are the groups whose f32 folded copies the kernels read from LW; the bf16 originals
// are kept here so every text-path group has its checkpoint bytes on the device.
struct LayerBf16 {
    uint16_t *in_ln   = nullptr, *post_ln = nullptr;              // input_layernorm / post_attention_layernorm [H=2048]
    uint16_t *qn      = nullptr, *kn      = nullptr;              // q_norm / k_norm [HD=256], full-attention layers
    uint16_t *conv    = nullptr;                                  // conv1d.weight [QKV*CONV=32768], linear-attn layers
    uint16_t *Alog    = nullptr, *dtb     = nullptr;              // A_log / dt_bias [LVH=32], linear-attn layers
    uint16_t *gnorm   = nullptr;                                  // linear_attn.norm.weight [LD=128], linear-attn layers
};
// 40 == MDL_NL; sized with a literal so this header compiles without model_layers.hpp
extern LayerBf16 g_Lbf[40];
extern uint16_t* g_fnorm_bf16;  // model.language_model.norm.weight [H=2048], on g_D[gpu_of(MDL_NL-1)]
// g_embed (declared in model_layers.hpp): embed_tokens.weight bf16 [VOC][H] on g_D[gpu_of(0)].

// ---- per-expert slices of one layer's expert tensors ----------------------------------------------------------------
// gate_up_proj [NE][2*MI][H]: expert e's gate rows are 0..MI-1, up rows MI..2*MI-1 (not interleaved).
// down_proj [NE][H][MI].  All bf16 device pointers on g_D[gpu_of(l)].
struct ExpertSlice {
    const uint16_t* gate_up;   // [2*MI][H] — the full concatenated slice
    const uint16_t* gate;      // [MI][H]   == gate_up
    const uint16_t* up;        // [MI][H]   == gate_up + MI*H  (MI*H = 512*2048 elements)
    const uint16_t* down;      // [H][MI]
};
// Returns the ExpertSlice for expert e of layer l.  Throws std::runtime_error when l or e is out of range.
ExpertSlice mdl_expert(int l, int e);

// ---- per-layer sequence state ---------------------------------------------------------------------------------------
// Linear-attention: S [LVH][LD][LD] f32 recurrent state, hist [CONV-1][QKV] f32 conv history (zeroed by reset).
// Full-attention: Kc / Vc [maxctx][NKV][HD] f32 KV cache (overwritten position by position, not zeroed by reset).
// All pointers are those of g_L[l] on g_D[gpu_of(l)].
struct LayerState {
    bool   full;
    float *S,  *hist;   // nullptr on full-attention layers
    float *Kc, *Vc;     // nullptr on linear-attention layers
};
// Returns the LayerState for layer l.  Throws std::runtime_error when l is out of range.
LayerState mdl_state(int l);
