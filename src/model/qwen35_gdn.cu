// qwen35_gdn.cu - the gated-delta-net mixer of the qwen3_5_moe linear_attention layers, run through the ported kernels
// (see qwen35_gdn.hpp for the data flow). Link with: src/kernels/cuda/ilu_native_gdn_pre.cu (conv_silu, l2_norm,
// beta_sigmoid, gate_softplus, out_norm), src/kernels/cuda/ix_gdn_port.cu (gdn_step_kernel) and one bf16_gemv_fp32_mmvf
// (src/kernels/cuda/native_bf16.cu or src/kernels/gpu/bf16_native.cu).
#include "qwen35_gdn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "baloon/ilu_native_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/prefill_kernels_api.hpp"
#include "qwen35_bf16.hpp"

// gdn_step_kernel's host entry (file scope in src/kernels/cuda/ix_gdn_port.cu): state [S][h_v][S]; per (h, j):
// s_i *= exp(gate[h]); d = (v - sum_i s_i k_i) * beta[h]; s_i += k_i d; o = sum_i s_i q_i; q/k head of h is h % h_k.
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
                     float* o, int S, int h_k, int h_v, cudaStream_t s);

namespace baloon {
namespace qwen35 {
namespace {

int code(cudaError_t e) { return e == cudaSuccess ? 0 : (int)e; }

#define GDN_TRY(expr) do { const int rc_ = (expr); if (rc_ != 0) return rc_; } while (0)

// mmvf: y[rows] = W[rows, cols] (bf16) . x[cols] (f32).
int mmvf(const uint16_t* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
    return code(kg::bf16_gemv_fp32_mmvf(W, x, y, rows, cols, s));
}

// Copies the 16 rows of a [16][128] head block into rows 2j and 2j+1 of a [32][128] block, so row h holds head h/2.
int expand_heads(const float* src, float* dst, cudaStream_t s) {
    const size_t row = (size_t)kGdnHeadDim * sizeof(float);
    for (int copy = 0; copy < kGdnHeadRatio; ++copy)
        GDN_TRY(code(cudaMemcpy2DAsync(dst + (size_t)copy * kGdnHeadDim, row * kGdnHeadRatio, src, row, row,
                                       kGdnKeyHeads, cudaMemcpyDeviceToDevice, s)));
    return 0;
}

}  // namespace

bool gdn_config_ok(int hidden_size, int linear_num_key_heads, int linear_num_value_heads, int linear_key_head_dim,
                   int linear_value_head_dim, int linear_conv_kernel_dim) {
    return hidden_size == kGdnHidden && linear_num_key_heads == kGdnKeyHeads && linear_num_value_heads == kGdnValueHeads &&
           linear_key_head_dim == kGdnHeadDim && linear_value_head_dim == kGdnHeadDim && linear_conv_kernel_dim == kGdnConvTaps;
}

// ---- state: the 4-tap conv history and the [32 x 128 x 128] f32 recurrent state, and their reset ----------------------------
int gdn_state_alloc(GdnState* st) {
    if (!st) return (int)cudaErrorInvalidValue;
    *st = GdnState{};
    GDN_TRY(code(cudaMalloc(&st->conv_hist, kGdnConvHistFloats * sizeof(float))));
    GDN_TRY(code(cudaMalloc(&st->ssm, kGdnStateFloats * sizeof(float))));
    GDN_TRY(code(cudaMemset(st->conv_hist, 0, kGdnConvHistFloats * sizeof(float))));
    return code(cudaMemset(st->ssm, 0, kGdnStateFloats * sizeof(float)));
}

int gdn_state_reset(const GdnState& st, cudaStream_t s) {
    GDN_TRY(code(cudaMemsetAsync(st.conv_hist, 0, kGdnConvHistFloats * sizeof(float), s)));
    return code(cudaMemsetAsync(st.ssm, 0, kGdnStateFloats * sizeof(float), s));
}

void gdn_state_free(GdnState* st) {
    if (!st) return;
    cudaFree(st->conv_hist);
    cudaFree(st->ssm);
    *st = GdnState{};
}

// ---- scratch ----------------------------------------------------------------------------------------------------------------
int gdn_scratch_alloc(GdnScratch* sc) {
    if (!sc) return (int)cudaErrorInvalidValue;
    *sc = GdnScratch{};
    struct Buf { float** p; size_t n; } bufs[] = {
        {&sc->qkv, kGdnQkvDim}, {&sc->conv, kGdnQkvDim}, {&sc->qn, kGdnKeyDim}, {&sc->kn, kGdnKeyDim},
        {&sc->qx, kGdnValueDim}, {&sc->kx, kGdnValueDim}, {&sc->z, kGdnValueDim}, {&sc->a, kGdnValueHeads},
        {&sc->b, kGdnValueHeads}, {&sc->beta, kGdnValueHeads}, {&sc->gate, kGdnValueHeads}, {&sc->o, kGdnValueDim},
        {&sc->y, kGdnValueDim}, {&sc->gate_open, kGdnValueDim},
    };
    for (const Buf& b : bufs) GDN_TRY(code(cudaMalloc((void**)b.p, b.n * sizeof(float))));
    const std::vector<float> inf((size_t)kGdnValueDim, INFINITY);
    GDN_TRY(code(cudaMemcpy(sc->gate_open, inf.data(), inf.size() * sizeof(float), cudaMemcpyHostToDevice)));
    GDN_TRY(code(cudaMalloc((void**)&sc->bits, kGdnQkvDim * sizeof(uint16_t))));   // the widest rounded vector, qkv
    return 0;
}

void gdn_scratch_free(GdnScratch* sc) {
    if (!sc) return;
    float* ps[] = {sc->qkv, sc->conv, sc->qn, sc->kn, sc->qx, sc->kx, sc->z, sc->a, sc->b, sc->beta, sc->gate, sc->o, sc->y, sc->gate_open};
    for (float* p : ps) cudaFree(p);
    cudaFree(sc->bits);
    *sc = GdnScratch{};
}

// ---- one token of one linear_attention layer -------------------------------------------------------------------------------
int gdn_forward(const GdnWeights& w, const GdnState& st, const GdnScratch& sc, const float* x, float* out, cudaStream_t s) {
    if (!s || !x || !out) return ilu_nat::kReject;
    if (!w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b || !w.conv1d || !w.dt_bias || !w.a_neg || !w.norm || !w.out_proj)
        return ilu_nat::kReject;
    if (!st.conv_hist || !st.ssm) return ilu_nat::kReject;
    void* vs = (void*)s;

    // The mmvf kernel computes qkv[8192], z[4096], a[32] and b[32] from the normed hidden x[2048].
    GDN_TRY(mmvf(w.in_proj_qkv, x, sc.qkv, kGdnQkvDim, kGdnHidden, s));
    GDN_TRY(mmvf(w.in_proj_z, x, sc.z, kGdnValueDim, kGdnHidden, s));
    GDN_TRY(mmvf(w.in_proj_a, x, sc.a, kGdnValueHeads, kGdnHidden, s));
    GDN_TRY(mmvf(w.in_proj_b, x, sc.b, kGdnValueHeads, kGdnHidden, s));
    // the four projections are bf16 tensors in the implementation (conv history then holds bf16 inputs, as its cache does)
    GDN_TRY(code(round_bf16_inplace(sc.qkv, sc.bits, kGdnQkvDim, s)));
    GDN_TRY(code(round_bf16_inplace(sc.z, sc.bits, kGdnValueDim, s)));
    GDN_TRY(code(round_bf16_inplace(sc.a, sc.bits, kGdnValueHeads, s)));
    GDN_TRY(code(round_bf16_inplace(sc.b, sc.bits, kGdnValueHeads, s)));

    // conv_silu runs with a 4-tap state per channel (3 past inputs + the current one) over all 8192 channels.
    GDN_TRY(ilu_nat::native_gdn_conv_silu(st.conv_hist, sc.qkv, w.conv1d, sc.conv, kGdnQkvDim, vs));
    // silu(conv1d(qkv)) is bf16 in the implementation
    GDN_TRY(code(round_bf16_inplace(sc.conv, sc.bits, kGdnQkvDim, s)));

    // After the conv the split is q[2048] | k[2048] | v[4096]; l2_norm on q and k (16 heads x 128), q scaled by 1/sqrt(128).
    const float* q = sc.conv;
    const float* k = sc.conv + kGdnKeyDim;
    const float* v = sc.conv + 2 * kGdnKeyDim;
    GDN_TRY(ilu_nat::native_gdn_l2_norm(q, sc.qn, kGdnKeyHeads, kGdnEps, 1.0f / std::sqrt((float)kGdnHeadDim), vs));
    // F.normalize(query_states, dim=-1, p=2).to(query_states.dtype): the scaled l2-normalised q is a bf16 tensor
    GDN_TRY(code(round_bf16_inplace(sc.qn, sc.bits, kGdnKeyDim, s)));
    GDN_TRY(ilu_nat::native_gdn_l2_norm(k, sc.kn, kGdnKeyHeads, kGdnEps, 1.0f, vs));
    // l2norm(query) and l2norm(key) run on the bf16 conv output, so the implementation holds both as bf16 tensors; only
    // then are they taken to f32 and query multiplied by 1/sqrt(128). q is normalised again unscaled, rounded, then scaled.
    GDN_TRY(ilu_nat::native_gdn_l2_norm(q, sc.qn, kGdnKeyHeads, kGdnEps, 1.0f, vs));
    GDN_TRY(code(round_bf16_inplace(sc.qn, sc.bits, kGdnKeyDim, s)));
    GDN_TRY(code(round_bf16_inplace(sc.kn, sc.bits, kGdnKeyDim, s)));
    GDN_TRY(code(kg::scale_inplace(sc.qn, 1.0f / std::sqrt((float)kGdnHeadDim), kGdnKeyDim, s)));
    // in HF, bf16_tensor * scalar keeps bf16 dtype; round the scaled q to bf16 to match.
    GDN_TRY(code(round_bf16_inplace(sc.qn, sc.bits, kGdnKeyDim, s)));
    // F.normalize(key_states, dim=-1, p=2).to(key_states.dtype): the l2-normalised k is a bf16 tensor
    GDN_TRY(code(round_bf16_inplace(sc.kn, sc.bits, kGdnKeyDim, s)));

    // beta_sigmoid gives beta.
    GDN_TRY(ilu_nat::native_gdn_beta_gate(sc.b, sc.beta, kGdnValueHeads, vs));
    // beta = b.sigmoid() on a bf16 tensor: bf16
    GDN_TRY(code(round_bf16_inplace(sc.beta, sc.bits, kGdnValueHeads, s)));

    // gate_softplus gives g = softplus(a + dt_bias) * (-exp(A_log)), the log of the decay; the exp that turns it into the
    // decay is applied by gdn_step_kernel itself (state *= exp(gate)), so g goes to the step unchanged.
    GDN_TRY(ilu_nat::native_gdn_gate(sc.a, w.dt_bias, w.a_neg, sc.gate, kGdnValueHeads, vs));
    // softplus(bf16(a) + bf16(dt_bias)) * bf16(-exp(A_log)) is a bf16 tensor in HF's bf16 model
    GDN_TRY(code(round_bf16_inplace(sc.gate, sc.bits, kGdnValueHeads, s)));
    // g = -A_log.float().exp() * F.softplus(a.float() + dt_bias) is computed in float32 and stays f32 (it is not a bf16
    // tensor): gate_softplus runs again over the bf16 a, so the decay exp(g) the step applies is the f32 one.
    GDN_TRY(ilu_nat::native_gdn_gate(sc.a, w.dt_bias, w.a_neg, sc.gate, kGdnValueHeads, vs));

    // gdn_step_kernel runs with the h/2 head pairing over the persistent [32 x 128 x 128] f32 state: q/k are expanded to
    // 32 heads (row h = head h/2) and the step is launched with h_k = h_v = 32, so its h % h_k pairing reads head h/2.
    GDN_TRY(expand_heads(sc.qn, sc.qx, s));
    GDN_TRY(expand_heads(sc.kn, sc.kx, s));
    GDN_TRY(code(::gdn_step(st.ssm, sc.qx, sc.kx, v, sc.gate, sc.beta, sc.o, kGdnHeadDim, kGdnValueHeads, kGdnValueHeads, s)));

    // Qwen3_5MoeRMSNormGated: on the CPU reference, torch_recurrent_gated_delta_rule returns f32
    // regardless of the q/k input dtype, so input_dtype = float32. The sequence is:
    //   weight_bf16 * RMSNorm(f32_o).to(f32)   [bf16 * f32 → f32 by type promotion, no intermediate rounding]
    //   then * silu(gate.to(f32))   [f32 * f32 → f32]
    //   then .to(f32) → f32 (no-op), out_proj casts f32 input to bf16
    // out_norm with w.norm as gamma computes RMSNorm(f32_o) * w.norm in f32; round_bf16_inplace
    // gives the bf16 value that out_proj reads (F.linear casts f32 input to bf16 for bf16 weight).
    // torch_recurrent_gated_delta_rule / torch_chunk_gated_delta_rule take initial_dtype = query.dtype (bf16) before their
    // f32 conversion and return core_attn_out.to(initial_dtype): the delta-rule output the gated norm reads is bf16.
    GDN_TRY(code(round_bf16_inplace(sc.o, sc.bits, kGdnValueDim, s)));
    GDN_TRY(ilu_nat::native_gdn_out_norm(sc.o, sc.gate_open, w.norm, sc.y, kGdnValueHeads, kGdnEps, vs));
    // Qwen3_5MoeRMSNormGated: weight * hidden.to(input_dtype) - the normalised o is a bf16 tensor before the product with
    // the bf16 weight, and that product is bf16 again. out_norm runs with a weight of ones (normalisation only), the result
    // is rounded, then multiplied by linear_attn.norm.weight per 128-wide head with the bf16 product.
    {
        static float* ones_dev[16] = {};
        int dev = 0;
        GDN_TRY(code(cudaGetDevice(&dev)));
        if (dev < 0 || dev >= 16) return ilu_nat::kReject;
        if (!ones_dev[dev]) {
            GDN_TRY(code(cudaMalloc((void**)&ones_dev[dev], kGdnHeadDim * sizeof(float))));
            const std::vector<float> one((size_t)kGdnHeadDim, 1.0f);
            GDN_TRY(code(cudaMemcpy(ones_dev[dev], one.data(), one.size() * sizeof(float), cudaMemcpyHostToDevice)));
        }
        GDN_TRY(ilu_nat::native_gdn_out_norm(sc.o, sc.gate_open, ones_dev[dev], sc.y, kGdnValueHeads, kGdnEps, vs));
        GDN_TRY(code(round_bf16_inplace(sc.y, sc.bits, kGdnValueDim, s)));
        GDN_TRY(code(mul_row_bf16(sc.y, w.norm, kGdnHeadDim, kGdnValueDim, s)));
    }
    // Qwen3_5MoeRMSNormGated * silu(z): HF's act_fn(gate) is a bf16 tensor before the product with the normed output.
    // silu_bf16 computes bf16(silu(z)) in-place on stream s; mul_bf16 computes bf16(y * silu_z) in-place on stream s.
    // The previous swiglu_pair fused these in f32 without the intermediate bf16 round, causing accumulated logit drift.
    GDN_TRY(code(silu_bf16(sc.z, sc.z, kGdnValueDim, s)));   // sc.z  = bf16(silu(z))
    GDN_TRY(code(mul_bf16(sc.y, sc.z, kGdnValueDim, s)));    // sc.y  = bf16(normed_output * silu_z)

    // then out_proj through mmvf on y rounded to bf16, as the implementation holds it: out[2048] = out_proj[2048, 4096] . y[4096].
    GDN_TRY(code(round_bf16_inplace(sc.y, sc.bits, kGdnValueDim, s)));
    GDN_TRY(mmvf(w.out_proj, sc.y, out, kGdnHidden, kGdnValueDim, s));
    // out_proj's output is bf16
    return code(round_bf16_inplace(out, sc.bits, kGdnHidden, s));
}

#undef GDN_TRY

}  // namespace qwen35
}  // namespace baloon
