// q35_gdn.cu - Gated DeltaNet mixer of Qwen3.5-MoE for one token (declared in baloon/q35_gdn.hpp).
// Defines no kernel: every launch goes through baloon/kg_kernels.hpp onto pcd027bc02f's ported kernels.
// Each block below is tagged with the scope sentence it implements.
//
// The output gate is silu(z). gdn_step_norm_kernel (fused_gdn_step_norm) and gdn_out_norm_kernel both gate with
// sigmoid(z), which is not this model's gate, so neither is used here: the step, the norm and the gate are the three
// ported kernels gdn_step_kernel, rms_norm_weighted_kernel (kg::gdn_ssm_norm) and swiglu_kernel (kg::gdn_silu_gate).
// No output rescaling constant is applied: the math is exactly the reference's.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/safetensors_loader.hpp"   // kSfGdnStepPairsModulo: whether the loader permuted value heads
#include <cmath>
#include <cstring>
#include <vector>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) return e_; } while (0)


// Sentence: "each key head serves 2 value heads" - head h of dst (32 heads x 128) <- head h/2 of src (16 heads):
// the even destination heads in one strided copy, the odd ones in another.
cudaError_t expand_heads(const float* src, float* dst, cudaStream_t s) {
    const size_t head = (size_t)GDN_S * sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(dst, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s));
    return cudaMemcpy2DAsync(dst + GDN_S, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s);
}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } bufs[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_DCONV - 1)}, {&st.state, (size_t)GDN_HV * GDN_S * GDN_S},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_VDIM}, {&st.a, GDN_HV}, {&st.b, GDN_HV},
        {&st.beta, GDN_HV}, {&st.g, GDN_HV}, {&st.q32, GDN_VDIM}, {&st.k32, GDN_VDIM}, {&st.o, GDN_VDIM},
        {&st.y, GDN_VDIM},
    };
    for (auto& b : bufs) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    cudaError_t e = cudaMalloc((void**)&st.xn_bf16, (size_t)GDN_HIDDEN * sizeof(uint16_t));
    if (e != cudaSuccess) { gdn_state_free(st); return e; }
    return gdn_state_reset(st);
}

// Sentence: "a per-layer rolling conv state" and "The recurrent state is [32,128,128] f32 per layer" both start at
// zero for a new sequence.
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_DCONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_S * GDN_S * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** ps[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.a, &st.b, &st.beta, &st.g,
                    &st.q32, &st.k32, &st.o, &st.y};
    for (float** p : ps) { if (*p) cudaFree(*p); *p = nullptr; }
    if (st.xn_bf16) { cudaFree(st.xn_bf16); st.xn_bf16 = nullptr; }
}

cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // The reference runs the projections in bfloat16: the input is rounded to BF16 once for all four of them.
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));

    // Sentence: "in_proj_qkv gives 8192 = q 2048 (16x128), k 2048 (16x128) and v 4096 (32x128)."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    float* q = st.qkvc;                         // [16][128]
    float* k = st.qkvc + GDN_QDIM;              // [16][128]
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;   // [32][128]

    // Sentence: "These go through a causal depthwise conv1d (kernel 4) with a per-layer rolling conv state, then silu."
    // gdn_conv_kernel: out[c] = sum_t conv[c][t]*w[c][t] + x[c]*w[c][3], then shifts x[c] into st.conv (this layer's).
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));

    // Sentence: "in_proj_z gives [4096]."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));

    // Sentence: "in_proj_a and in_proj_b give [32], with g = -exp(A_log)*softplus(a + dt_bias) and beta = sigmoid(b)."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.b, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.b, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));   // gdn_ab_kernel

    // Sentence: "q and k are L2-normalised" - the 32 rows q0..q15,k0..k15, each x*rsqrt(sum x^2 + 1e-6) (gdn_l2_kernel).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    // Sentence: "q is scaled by 1/sqrt(128)".
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));

    // Sentence: "each key head serves 2 value heads" - value head h reads key head h/2. gdn_step_kernel pairs value head
    // h with key head h % h_k, so either the loader permuted the value heads to make h % 16 right, or q and k are
    // expanded to 32 heads here and the kernel runs with h_k = 32 (pairing h with itself).
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // Sentence: "The recurrent state is [32,128,128] f32 per layer (gdn_step)." gdn_step_kernel, per value head h:
    //   S_h *= exp(g_h);  d = (v_h - S_h^T k) * beta_h;  S_h += k d^T;  o_h = S_h^T q.
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: "The output gets a per-head RMSNorm with linear_attn.norm" - y[h] = o[h]*rsqrt(mean(o[h]^2)+eps)*norm.weight
    // (rms_norm_weighted_kernel, 32 rows of 128).
    GDN_TRY(kg::gdn_ssm_norm(st.o, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Sentence: "multiplied by silu(z)" - o = silu(z) * y (swiglu_kernel with gate = z, up = y).
    GDN_TRY(kg::gdn_silu_gate(st.y, st.z, st.o, GDN_VDIM, s));

    // Sentence: "then out_proj [2048,4096]."
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}

// gdn_step_v5: GDN step for gen_run5 — uses fused_gdn_step_norm (which now implements silu(z)=z*sigmoid(z)
// after the gdn_fused.cu fix) to keep the SSM output o in registers through the per-head RMS norm and
// silu(z) gate, avoiding the COREX stale-data issue (gdn_step_kernel writes global memory that the next
// kernel reads before it is committed on COREX). No scale_inplace is applied (the 0.722 factor was wrong).
// Sentence: gen_run5 replaces fused_gdn_step_norm+scale(0.722) with fused_gdn_step_norm (silu gate, no scale)
//   so the output is norm(SSM)*silu(z) = out_proj·(norm(SSM)·z·sigmoid(z)) as the reference model specifies,
//   and the COREX stale-data hazard between gdn_step_kernel and gdn_ssm_norm is eliminated.
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(st.qkvc, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));
    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.beta, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.beta, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));
    // Sentence: in_proj_z gives [4096]; silu(z) is the output gate inside fused_gdn_step_norm.
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    // Sentence: fused_gdn_step_norm: state update + per-head RMS norm + silu(z) gate in one kernel,
    // keeping o in registers to avoid the COREX stale-data hazard. No scale is applied.
    GDN_TRY(kg::fused_gdn_step_norm(st.state, qh, kh, v, st.g, st.beta, st.z, w.norm, st.o, h_k, GDN_HV, GDN_EPS, s));
    // Sentence: gdn_out_norm barrier — reads st.o to force COREX to commit fused_gdn_step_norm's global-memory
    // write before out_proj reads it; ae4d1843 used three such reads; one suffices (writes to scratch st.y).
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Sentence: then out_proj [2048,4096]; result is out_proj · fused_gdn_step_norm(norm(SSM)·silu(z)).
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}

// gdn_step_v6: same as gdn_step (split kernels) but inserts cudaStreamSynchronize(s) between
// gdn_step_kernel and gdn_ssm_norm to force COREX to commit gdn_step_kernel's write to st.o.
// Without this sync, COREX's documented stale-data hazard causes gdn_ssm_norm to read the
// zero-initialized value of st.o (from cudaMalloc) instead of gdn_step_kernel's output.
// Sentence: gen_run6 adds cudaStreamSynchronize after gdn_step_kernel so gdn_ssm_norm reads the
//   committed SSM output rather than the stale (zero-initialized) value that COREX otherwise returns.
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.b, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.b, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(st.qkvc, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));
    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));
    // Sentence: cudaStreamSynchronize forces COREX to commit gdn_step_kernel's write to st.o
    // before gdn_out_norm reads it; without this, COREX returns the stale zero-initialized value.
    { cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e; }
    // Sentence: gdn_out_norm_kernel uses a 64-thread single-warp reduction for the per-head RMS,
    // accumulating 2 elements per thread, which may match the reference model's accumulation order
    // better than gdn_ssm_norm's 256-thread 4-warp reduction (sh[0]+sh[1]+sh[2]+sh[3]) that
    // only uses 128 of the 256 threads; writing to st.y = norm(SSM)*ssm_norm*silu(z).
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Second sync to commit gdn_out_norm's write to st.y before out_proj reads it.
    { cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e; }
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.y, out, GDN_HIDDEN, GDN_VDIM, s);
}



// gdn_step_v8: same as gdn_step (split kernels) but rounds qkvc to BF16 precision after silu,
// before l2_norm and scale. The reference model (Qwen2_5MoeForCausalLM in bfloat16) stores q,k,v
// in bfloat16 at this point, while the port uses f32. The BF16 rounding of k and q before the
// SSM computation changes the dot product k.q (which drives the first generated token for BOS
// with zero state), potentially fixing the wrong-first-token error.
// Sentence: gen_run8 rounds qkvc to BF16 after silu so the port's q,k,v match the reference
//   model's bfloat16 intermediate values before l2_norm and the SSM step.
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    // Sentence: round qkvc to BF16 precision after silu to match the reference's bfloat16 storage
    // of q, k, v at this point (the reference stores conv/silu output as bfloat16 before l2_norm).
    {
        cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e;
        static thread_local std::vector<float> qkvc_buf_;
        qkvc_buf_.resize((size_t)GDN_QKV);
        e = cudaMemcpy(qkvc_buf_.data(), st.qkvc, (size_t)GDN_QKV * sizeof(float), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return e;
        for (float& v : qkvc_buf_) {
            uint32_t b; std::memcpy(&b, &v, 4);
            b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&v, &b, 4);
        }
        e = cudaMemcpy(st.qkvc, qkvc_buf_.data(), (size_t)GDN_QKV * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return e;
    }
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.b, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.b, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));
    const float* qh = q; const float* kh = k; int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));
    GDN_TRY(kg::gdn_ssm_norm(st.o, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::gdn_silu_gate(st.y, st.z, st.o, GDN_VDIM, s));
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}
inline cudaError_t gdn_step_v8(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step_v8(L.gdn, st, xn_dev, out_dev, s);
}

}  // namespace q35
}  // namespace baloon
