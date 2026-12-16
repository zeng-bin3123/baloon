// text_missing_kernels.hpp - the two text-path kernels of the hybrid GDN / full-attention / MoE checkpoint that no unit ported,
// with their host launchers, scalar CPU references and a random-data self-test (src/model/text_missing_kernels.cu).
//
// 1. Gated GDN output norm (model.language_model.layers.{i}.linear_attn.norm.weight): for every 128-wide value-head row o of the
//    GDN output and the matching 128-slice z of in_proj_z·x,
//        y = o * rsqrt(mean(o^2) + 1e-6) * w * silu(z)          (plain w, not 1+w; silu gate, not sigmoid)
// 2. Decode attention of the full-attention layers over the KV cache that self_attn.k_proj / v_proj fill:
//    16 query heads of dim 256, 2 KV heads (kv head = query head / 8), scale 1/16 (= 256^-0.5), numerically stable softmax
//    over cached positions 0..pos. The cache is read row by row with an online softmax, so the context is bounded only by the
//    cache the caller allocated (at least 4096 positions is the requirement; nothing in the kernel caps it).
//
// Layouts (all float, row-major, the ones src/model/generate_model.cu uses):
//    gated norm : o, z, y   [rows][128]      w [128]                  (y may alias o)
//    attention  : q, out    [n][16][256]     K, V [ctx][2][256]       token t of the batch sits at position p0 + t
//                 gate (optional) : element (t, h, d) at gate[t * gate_tok_stride + h * gate_head_stride + d];
//                 when given, out = attention * sigmoid(gate) (the attn_output_gate of the checkpoint).
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace baloon {
namespace textk {

constexpr int kGdnHeadDim = 128;     // linear_value_head_dim
constexpr float kNormEps = 1e-6f;    // rms_norm_eps

constexpr int kAttnHeads = 16;       // num_attention_heads
constexpr int kAttnKvHeads = 2;      // num_key_value_heads
constexpr int kAttnHeadDim = 256;    // head_dim
constexpr int kAttnGroup = kAttnHeads / kAttnKvHeads;   // 8 query heads per KV head
constexpr float kAttnScale = 0.0625f;                   // 1/16 = 256^-0.5
constexpr int kAttnMinContext = 4096;                   // the context the kernel is checked at

// ---- device launchers (asynchronous on `stream`; return the launch error) ----------------------------------------------
// rows = tokens * 32 value heads.
cudaError_t gdn_gated_norm(const float* o, const float* z, const float* w, float* y, int rows, cudaStream_t stream = 0);

// n tokens at positions p0 .. p0+n-1; the cache must already hold positions 0 .. p0+n-1. ctx_cap is the number of positions
// the cache was allocated for: the launch is refused (cudaErrorInvalidValue) when p0 + n > ctx_cap or an argument is invalid.
cudaError_t decode_attention(const float* q, const float* K, const float* V, const float* gate, size_t gate_tok_stride,
                             size_t gate_head_stride, float* out, int n, int p0, int ctx_cap, cudaStream_t stream = 0);

// ---- scalar CPU references (double accumulation) -----------------------------------------------------------------------
void gdn_gated_norm_ref(const float* o, const float* z, const float* w, float* y, int rows);
void decode_attention_ref(const float* q, const float* K, const float* V, const float* gate, size_t gate_tok_stride,
                          size_t gate_head_stride, float* out, int n, int p0);

// ---- self-test: both kernels against the references on random data (contexts up to kAttnMinContext). ------------------
// Returns the number of failed checks (0 = pass); prints one line per check when verbose.
int text_missing_selftest(unsigned seed = 1234u, bool verbose = true);

}  // namespace textk
}  // namespace baloon

