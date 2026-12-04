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
