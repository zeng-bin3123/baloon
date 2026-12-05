// qsa_layer_geometry.hpp — Qwen3.5-MoE QSA sub-layer layout constants.
// CPU-safe (no CUDA headers). Shared by qsa_bf16_layer_detail.cuh (device code)
// and the qsa_sublayer_parity.cpp host-only parity test (via qsa_sublayer_shim.hpp).
//
// Qwen3.5-MoE text_config (config.json):
//   hidden_size         = 2048  → kHidden
//   num_attention_heads = 16    → kHeads
//   head_dim            = 256   → kHeadDim
//
// q_proj output layout: [kHeads × (kHeadDim q-rows + kHeadDim gate-rows)]
//   row of q for head h, dim d  : h * 2*kHeadDim + d
//   row of gate for head h, dim d: h * 2*kHeadDim + kHeadDim + d
#pragma once
#include <cstdint>
#include "baloon/f16_bits.hpp"  // baloon::f16bits::f16_from_f32 / f32_from_f16, used by f16_round

namespace baloon {
namespace kg {
namespace qsa_layer {

// Model geometry (Qwen3.5-MoE)
static constexpr int kHidden  = 2048;
static constexpr int kHeads   = 16;
static constexpr int kHeadDim = 256;

// kQDim = kHeads * kHeadDim (q or gate output dimension after split)
static constexpr int kQDim  = kHeads * kHeadDim;      // 4096
// kQRows = kHeads * kHeadDim * 2 (full q_proj output: q + gate interleaved per head)
static constexpr int kQRows = kHeads * kHeadDim * 2;  // 8192

// Row index of q-dimension d in head h inside q_proj's output vector.
// Layout: [q(0..kHeadDim-1), gate(0..kHeadDim-1)] per head, heads contiguous.
inline int q_row(int h, int d)    { return h * (kHeadDim * 2) + d; }
// Row index of gate-dimension d in head h.
inline int gate_row(int h, int d) { return h * (kHeadDim * 2) + kHeadDim + d; }

}  // namespace qsa_layer
}  // namespace kg
}  // namespace baloon
#ifndef QSA_NO_GLOBAL_CONSTS  // set when compiling qsa_layer_parity.cu to suppress global H/HD/NKV/HALF/EPS (they live in namespace ref_attn there)
// File-scope constants used by qsa_layer_parity.cu test_full_attention_step and test_mrope_equals_neox_for_text.
// These are defined here (geometry header) to make them available wherever qsa_layer_parity includes this header.
static constexpr int    H    = baloon::kg::qsa_layer::kHeads;    // 16 query heads
static constexpr int    HD   = baloon::kg::qsa_layer::kHeadDim;  // 256 head dim
static constexpr int    NKV  = 2;    // num_key_value_heads
static constexpr int    HALF = 32;   // NeoX rope: 64-dim rotary => 32 pairs
static constexpr double EPS  = 1e-6; // rms_norm_eps
#include <cmath>
static inline double neox_angle(int idx, int pos) { return (double)pos / std::pow(1e7, 2.0 * idx / 64.0); }
// Additional helpers for test_full_attention_step: f16 rounding, attention scale, rope constants.
// Wrapped in an include-guard so attention can also define these without redefinition.
#ifndef QSA_GEOMETRY_ATTN_HELPERS
#define QSA_GEOMETRY_ATTN_HELPERS
static inline double f16_round(double x) { return (double)baloon::f16bits::f32_from_f16(baloon::f16bits::f16_from_f32((float)x)); }
static constexpr double SCALE = 0.0625;   // 1/sqrt(head_dim=256) = 1/16
static constexpr int    ROT   = 64;        // partial_rotary_factor=0.25 * head_dim=256
static constexpr double THETA = 1e7;       // rope_theta from config.json
#endif  // QSA_GEOMETRY_ATTN_HELPERS
#endif  // QSA_NO_GLOBAL_CONSTS
