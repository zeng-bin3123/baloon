// qwen35_gdn.hpp - the gated-delta-net mixer of the 30 linear_attention layers of the qwen3_5_moe text model
// (/tmp/model: hidden 2048, linear_num_key_heads 16, linear_num_value_heads 32, key/value head dim 128, conv kernel 4).
//
// One call of gdn_forward runs one token of one linear_attention layer, entirely through the ported kernels:
//   qkv[8192], z[4096], a[32], b[32]   bf16_f32_mmvf_kernel        (baloon::kg::bf16_gemv_fp32_mmvf)
//   4-tap causal conv + SiLU            conv_silu                   (baloon::ilu_nat::native_gdn_conv_silu)
//   l2 norm of q and k (16 x 128)       l2_norm                     (baloon::ilu_nat::native_gdn_l2_norm), q scaled 1/sqrt(128)
//   beta = sigmoid(b)                   beta_sigmoid                (baloon::ilu_nat::native_gdn_beta_gate)
//   g = softplus(a + dt_bias) * a_neg   gate_softplus               (baloon::ilu_nat::native_gdn_gate); exp(g) is the decay
//   recurrent step over the state       gdn_step_kernel             (::gdn_step of src/kernels/cuda/ix_gdn_port.cu)
//   RMSNorm(o) * w * silu(z), eps 1e-6  out_norm (gate open), swiglu_pair_kernel (baloon::ilu_nat::native_gdn_out_norm, pk::swiglu_pair)
//   out_proj [2048 x 4096]              bf16_f32_mmvf_kernel
//
// Head pairing: HF repeats each q/k head for two value heads (value head h reads q/k head h/2), while the ported step
// pairs h % h_k. This part keeps the checkpoint's value-head order (the weights part must NOT permute value heads) and
// instead expands the 16 normalised q/k heads to 32 (rows 2j and 2j+1 = head j) and runs the step with h_k = h_v = 32,
// so h % 32 = h reads expanded row h = head h/2.
//
// Weights the caller provides (device pointers, see GdnWeights): the bf16 projections as stored in the checkpoint, and
// f32 copies of conv1d.weight, dt_bias, a_neg = -exp(A_log) (computed at load) and norm.weight (used as is, no 1+w).
#pragma once
#include "qwen35_weights.hpp"  // pull in first: its GdnWeights definition takes precedence over ours below
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace baloon {
namespace qwen35 {

// ---- geometry of the linear_attention mixer, as config.json states it ----------------------------------------------------
constexpr int kGdnHidden = 2048;                         // hidden_size
constexpr int kGdnKeyHeads = 16;                         // linear_num_key_heads
constexpr int kGdnValueHeads = 32;                       // linear_num_value_heads
constexpr int kGdnHeadDim = 128;                         // linear_key_head_dim == linear_value_head_dim
constexpr int kGdnConvTaps = 4;                          // linear_conv_kernel_dim
constexpr int kGdnKeyDim = kGdnKeyHeads * kGdnHeadDim;   // 2048 = q width = k width
constexpr int kGdnValueDim = kGdnValueHeads * kGdnHeadDim;   // 4096 = v width = z width
constexpr int kGdnQkvDim = 2 * kGdnKeyDim + kGdnValueDim;    // 8192 = in_proj_qkv rows = conv channels
constexpr float kGdnEps = 1e-6f;                         // rms_norm_eps, also the l2-norm eps
constexpr size_t kGdnStateFloats = (size_t)kGdnValueHeads * kGdnHeadDim * kGdnHeadDim;   // 32 x 128 x 128
constexpr int kGdnHeadRatio = kGdnValueHeads / kGdnKeyHeads;                             // 2: value head h reads q/k head h/2
constexpr size_t kGdnConvHistFloats = (size_t)kGdnQkvDim * (kGdnConvTaps - 1);          // 3 past inputs per channel
static_assert(kGdnHeadRatio * kGdnKeyHeads == kGdnValueHeads, "value heads must be an exact multiple of key heads");

// Checks the config.json values this part is built for; returns false (and leaves the run to refuse) on any mismatch.
bool gdn_config_ok(int hidden_size, int linear_num_key_heads, int linear_num_value_heads, int linear_key_head_dim,
                   int linear_value_head_dim, int linear_conv_kernel_dim);

// Device pointers of one linear_attention layer's weights.
#ifndef BALOON_QWEN35_GDNWEIGHTS_COMPAT  // skip if qwen35_weights.hpp's GdnWeights (with a_neg alias) already defined it
struct GdnWeights {
    const uint16_t* in_proj_qkv = nullptr;   // bf16 [8192, 2048]
    const uint16_t* in_proj_z = nullptr;     // bf16 [4096, 2048]
    const uint16_t* in_proj_a = nullptr;     // bf16 [32, 2048]
    const uint16_t* in_proj_b = nullptr;     // bf16 [32, 2048]
    const float* conv1d = nullptr;           // f32 [8192 * 4], conv1d.weight [8192,1,4] flattened; tap 3 meets the current input
    const float* dt_bias = nullptr;          // f32 [32]
    const float* a_neg = nullptr;            // f32 [32], -exp(A_log)
    const float* norm = nullptr;             // f32 [128], linear_attn.norm.weight as is
    const uint16_t* out_proj = nullptr;      // bf16 [2048, 4096]
};
#endif  // BALOON_QWEN35_GDNWEIGHTS_COMPAT

// The recurrent state one layer carries from token to token. Owned by this part.
struct GdnState {
    float* conv_hist = nullptr;   // [8192][3]: the last three conv inputs of every channel, oldest first
    float* ssm = nullptr;         // [128][32][128] f32 (the ported step's [S][h_v][S] layout), 32 x 128 x 128 floats
};

// Per-device working buffers of one token; one set serves every layer run on the same stream.
struct GdnScratch {
    float* qkv = nullptr;    // [8192] projection
    float* conv = nullptr;   // [8192] conv + SiLU output: q[2048] | k[2048] | v[4096]
    float* qn = nullptr;     // [16][128] l2-normalised q, scaled by 1/sqrt(128)
    float* kn = nullptr;     // [16][128] l2-normalised k
    float* qx = nullptr;     // [32][128] q expanded to value heads (row h = head h/2)
    float* kx = nullptr;     // [32][128] k expanded to value heads
    float* z = nullptr;      // [4096]
    float* a = nullptr;      // [32]
    float* b = nullptr;      // [32]
    float* beta = nullptr;   // [32]
    float* gate = nullptr;   // [32] log of the decay
    float* o = nullptr;      // [4096] step output
    float* y = nullptr;      // [4096] gated norm output
    uint16_t* bits = nullptr; // [4096] bf16 bits for the rounding of the out_proj input
    float* gate_open = nullptr; // [4096] +inf: out_norm's gate sigmoid(+inf) = 1 exactly, so out_norm gives RMSNorm(o) * w
};

// Allocates the state on the current device and zeroes it. Returns 0 or a cudaError_t value.
int gdn_state_alloc(GdnState* st);
// Zeroes the conv history and the recurrent state (start of a new sequence). Returns 0 or a cudaError_t value.
int gdn_state_reset(const GdnState& st, cudaStream_t s);
void gdn_state_free(GdnState* st);

// Allocates the scratch on the current device. Returns 0 or a cudaError_t value.
int gdn_scratch_alloc(GdnScratch* sc);
void gdn_scratch_free(GdnScratch* sc);

// One token: out[2048] = out_proj(RMSNorm(step(...)) * norm * silu(z)) for the normed hidden x[2048].
// x and out must not alias the scratch. The stream must be non-null (the ported preprocessing kernels require it).
// Returns 0, -1 when a ported launcher rejects its arguments, or a cudaError_t value.
int gdn_forward(const GdnWeights& w, const GdnState& st, const GdnScratch& sc, const float* x, float* out, cudaStream_t s);

}  // namespace qwen35
}  // namespace baloon
