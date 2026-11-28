// ilu_gdn_weak_stubs.cu - weak stub definitions of the ilu_gdn host API (baloon/ilu_gdn_kernels.hpp).
// Purpose: src/kernels/gpu/*.cu is compiled into $KG; elementwise_parity links with $KG in the
// for-loop pass (before $ILU is compiled).  Without stubs the link fails on undefined references to
// ilu_gdn::beta_sigmoid / gate_from_alpha / row_norm / out_rms_gate / conv_silu / step.
// These weak definitions satisfy the linker; the real (strong) implementations in
// src/ilu_gdn_prep.cu and src/ilu_gdn_warp_step.cu override them in the final $KG $ILU link.
// Sentence: applies a weighted RMS normalization in-place to the hidden state using one
// input_layernorm or post_attention_layernorm weight vector.
namespace baloon {
namespace ilu_gdn {

__attribute__((weak))
int beta_sigmoid(const float*, float*, int, void*) { return -1; }

__attribute__((weak))
int gate_from_alpha(const float*, const float*, const float*, float*, int, void*) { return -1; }

__attribute__((weak))
int row_norm(float*, int, float, bool, void*) { return -1; }

__attribute__((weak))
int out_rms_gate(const float*, const float*, const float*, float*, int, float, void*) { return -1; }

__attribute__((weak))
int conv_silu(float*, const float*, const float*, float*, int, void*) { return -1; }

__attribute__((weak))
int step(float*, const float*, const float*, const float*, const float*, const float*,
         float*, int, int, int, float, void*) { return -1; }

}  // namespace ilu_gdn
}  // namespace baloon

