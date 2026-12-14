// gdn_layer.cu - GDN (gated delta net) linear-attention layer of the 30 layers i % 4 != 3, invoked by generate_model.cu.
// No __global__ kernels here; all device work is in src/kernels/gpu/gdn_model_wrappers.cu ($KG):
//   in_proj_qkv / in_proj_z      -> bf16_gemv_warp_kernel (kg::bf16_gemv), mixed [T][8192] = q 2048 | k 2048 | v 4096, z [T][4096]
//   in_proj_a / in_proj_b, A_log, dt_bias -> gdn_ab_multi_kernel: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
//   conv1d [8192][4], causal     -> gdn_conv_l2_multi_kernel, silu, L2 of the 16 q and 16 k heads (q also * 128^-0.5),
//                                   history [3][8192] advanced by gdn_conv_commit_kernel
//   recurrence + norm.weight     -> gdn_step_norm_multi_kernel (32 value heads, key head = value head / 2, head 128),
//                                   then * silu(z)
//   out_proj [2048][4096]        -> bf16_gemv_warp_kernel, added into x
// Windows of 2..8 tokens take the multi-token kernels above; a single decode token takes the fused one-token kernels of
// gdn_fused.cu / gdn_native_pre.cu, which keep the same state layouts.
#include <cstdint>
#include "baloon/model_layers.hpp"

// defined in src/kernels/gpu/gdn_model_wrappers.cu; stream nullptr = its own per-device stream, ordered after and before
// the legacy default stream that generate_model.cu's other kernels run on.
extern "C" int gdn_model_layer_forward(const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
                                       const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
                                       const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x,
                                       int T, void* stream);
extern "C" void gdn_model_state_floats(long long* ssm_floats, long long* conv_floats);

// model_gdn_forward - declared in include/baloon/model_layers.hpp, called by generate_model.cu's layer_fwd for every
// linear-attention layer on the layer's device. xn [T][H] is the input-layernorm output; the layer's output is ADDED to
// x [T][H]. ssm_state holds LVH*LD*LD floats and conv_state (CONV-1)*QKV floats ([QKV][CONV-1]); both are owned by the
// model part (zeroed by reset) and carried across calls, so prefill windows and decode tokens continue one sequence.
// Returns 0 on success, -1 on a rejected argument, or a cudaError_t value.
extern "C" int model_gdn_forward(const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
                                 const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
                                 const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x, int T) {
    // the state sizes the model part allocates must be the ones the kernels walk
    long long ssm_floats = 0, conv_floats = 0;
    gdn_model_state_floats(&ssm_floats, &conv_floats);
    if (ssm_floats != (long long)MDL_LVH * MDL_LD * MDL_LD || conv_floats != (long long)(MDL_CONV - 1) * MDL_QKV) return -1;
    if (T < 1) return -1;
    // T > MDL_NBM is split into windows of at most 8 inside gdn_model_layer_forward
    return gdn_model_layer_forward(w_qkv, w_z, w_a, w_b, w_out, conv_w, a_log, dt_bias, norm_w, ssm_state, conv_state, xn, x, T,
                                   nullptr);
}
