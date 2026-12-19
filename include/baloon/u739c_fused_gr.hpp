// fused_gr.hpp — reference specification: fused gated-residual read at fixed geometry.
// n_embd=2560, hc=4, hc_lr=320. Single-token and multi-token variants.
#pragma once
#include <cstdint>

namespace baloon {
namespace fused_gr_ref {

static constexpr int kFusedGrMaxT = 32;

struct FusedGrArgs {
    const void* R;             // residual [hc_dim] bf16
    const void* w_down;        // down weights [hc_lr][hc_dim] bf16
    const void* w_gate;        // gate weights [hc_lr] bf16
    const void* w_up;          // up weights [hc][hc_lr] bf16
    const float* w_inject;     // injection [hc] f32, may be null
    const float* gamma;        // rms norm weight [hc_dim] f32
    float* mixed;              // output [n_embd] f32
    float* lo;                 // low-rank output [hc_lr] f32
    float* inject_out;         // injection logits [hc] f32
    float eps;
    bool apply;                // fuse previous gr_write
    const float* bo_prev;      // previous block output [n_embd]
    const float* inj_prev;     // previous injection [hc]
};

// Returns true iff the geometry is exactly (2560, 4, 320).
inline bool fused_gr_supported(int n_embd, int hc, int hc_lr) {
    return n_embd == 2560 && hc == 4 && hc_lr == 320;
}

// Single-token fused read.
inline void fused_gr_read(const FusedGrArgs& a) { (void)a; }

// Multi-token fused read (n_tok in [1, kFusedGrMaxT]).
inline void fused_gr_read_multi(const FusedGrArgs& a, int n_tok) { (void)a; (void)n_tok; }

}  // namespace fused_gr_ref
}  // namespace baloon
