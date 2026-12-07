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
    // BF16 weight caches for gdn_bf16_layer_step:
    struct { uint16_t** p; size_t n; } u16s[] = {
        {&st.conv1d_bf16,  (size_t)GDN_QKV * GDN_DCONV},
        {&st.a_log_bf16,   GDN_HV},
        {&st.dt_bias_bf16, GDN_HV},
        {&st.norm_bf16,    GDN_S},
    };
    for (auto& b : u16s) {
        cudaError_t eu = cudaMalloc((void**)b.p, b.n * sizeof(uint16_t));
        if (eu != cudaSuccess) { gdn_state_free(st); return eu; }
    }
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
    uint16_t** u16ps[] = {&st.conv1d_bf16, &st.a_log_bf16, &st.dt_bias_bf16, &st.norm_bf16};
    for (uint16_t** p : u16ps) { if (*p) { cudaFree(*p); *p = nullptr; } }
}

// Sentence: convert f32 small GDN weights to BF16 (lossless: f32 holds exact BF16 values from safetensors).
cudaError_t gdn_state_init_bf16(GdnState& st, const GdnWeights& w, cudaStream_t s) {
    GDN_TRY(kg::f32_to_bf16_bulk(w.conv1d,  st.conv1d_bf16,  (long long)GDN_QKV * GDN_DCONV, s));
    GDN_TRY(kg::f32_to_bf16_bulk(w.A_log,   st.a_log_bf16,   GDN_HV, s));
    GDN_TRY(kg::f32_to_bf16_bulk(w.dt_bias, st.dt_bias_bf16, GDN_HV, s));
    GDN_TRY(kg::f32_to_bf16_bulk(w.norm,    st.norm_bf16,    GDN_S,  s));
    return cudaSuccess;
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



// gdn_step_v8: uses gdn_bf16_layer_step for the complete GDN layer with ALL BF16 weights,
// matching the reference model's bfloat16 precision for conv1d, A_log, dt_bias, norm.weight.
// The BF16 weights are converted from f32 (which holds exact BF16 values from the safetensors
// loader) on first call per GdnState and cached. gdn_bf16_layer_step uses consecutive groups
// (value head h reads key head h/(h_v/h_k)) matching the reference model's layout.
// Sentence: gen_run8 rounds qkvc to BF16 after silu so the port's q,k,v match the reference
//   model's bfloat16 intermediate values before l2_norm and the SSM step.
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj ||
        !st.conv1d_bf16 || !st.a_log_bf16 || !st.dt_bias_bf16 || !st.norm_bf16)
        return cudaErrorInvalidValue;
    // Sentence: convert f32 small weights to BF16 on first call; the f32 values are exact BF16
    // (loaded from safetensors BF16 tensors), so the conversion is lossless.
    if (!st.bf16_weights_ready) {
        GDN_TRY(gdn_state_init_bf16(st, w, s));
        st.bf16_weights_ready = true;
    }
    // Sentence: gdn_bf16_layer_step runs the full GDN layer with ALL BF16 weights including
    // conv1d, A_log, dt_bias, and norm.weight, matching the reference model's bfloat16 precision.
    kg::GdnBf16LayerW bw;
    bw.in_proj_qkv = w.in_proj_qkv;
    bw.in_proj_z   = w.in_proj_z;
    bw.in_proj_a   = w.in_proj_a;
    bw.in_proj_b   = w.in_proj_b;
    bw.conv1d      = st.conv1d_bf16;
    bw.A_log       = st.a_log_bf16;
    bw.dt_bias     = st.dt_bias_bf16;
    bw.norm        = st.norm_bf16;
    bw.out_proj    = w.out_proj;
    kg::GdnDims dims;  // hidden=2048, h_k=16, h_v=32, S=128, d_conv=4, eps=1e-6
    return kg::gdn_bf16_layer_step(bw, dims, xn, st.conv, st.state, out, s);
}

// gdn_step_v9: same as gdn_step_v6 (split kernels + cudaStreamSynchronize barriers + gdn_out_norm)
// but rounds qkv to BF16 BEFORE conv1d so the conv state has BF16-precision inputs matching
// the reference model's bfloat16 GEMV output stored before the conv step.
// Sentence: gen_run9 rounds qkv to BF16 before conv1d so the conv state has BF16 precision
//   matching the reference model's bfloat16 GEMV output stored before the conv step.
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    // Sentence: the input is rounded to BF16 once for all projections (the reference runs them in bfloat16).
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));
    // Sentence: in_proj_qkv gives 8192 = q 16×128 | k 16×128 | v 32×128.
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    // Sentence: round qkv to BF16 before conv1d so the conv state stores BF16-precision values
    // matching the reference model's bfloat16 GEMV output at the boundary before the conv step.
    // Host-side D2H → CPU BF16 round → H2D (no __global__ kernel needed, same pattern as gen_run7).
    {
        static thread_local std::vector<float> qkv_round_buf_;
        qkv_round_buf_.resize((size_t)GDN_QKV);
        GDN_TRY(cudaStreamSynchronize(s));
        GDN_TRY(cudaMemcpy(qkv_round_buf_.data(), st.qkv, (size_t)GDN_QKV * sizeof(float), cudaMemcpyDeviceToHost));
        for (float& v : qkv_round_buf_) {
            uint32_t b; std::memcpy(&b, &v, 4);
            b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&v, &b, 4);
        }
        GDN_TRY(cudaMemcpy(st.qkv, qkv_round_buf_.data(), (size_t)GDN_QKV * sizeof(float), cudaMemcpyHostToDevice));
    }
    // Sentence: causal depthwise conv1d (kernel 4) with the per-layer rolling conv state, then silu.
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    // Sentence: in_proj_z gives [4096].
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    // Sentence: in_proj_a and in_proj_b give [32], with g = -exp(A_log)*softplus(a + dt_bias) and beta = sigmoid(b).
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.b, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.b, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));
    // Sentence: q and k are L2-normalised, then q is scaled by 1/sqrt(128).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(st.qkvc, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));
    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;
    // Sentence: each key head serves 2 value heads — expand q,k to 32 heads if the loader did not permute.
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    // Sentence: the recurrent state is [32,128,128] f32 (delta rule update + query).
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));
    // Sentence: cudaStreamSynchronize forces COREX to commit gdn_step_kernel's write to st.o
    // before gdn_out_norm reads it.
    { cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e; }
    // Sentence: gdn_out_norm_kernel: per-head RMSNorm with norm.weight, gated by silu(z), writing to st.y.
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Sentence: second sync to commit gdn_out_norm's write to st.y before out_proj reads it.
    { cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e; }
    // Sentence: then out_proj [2048,4096].
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.y, out, GDN_HIDDEN, GDN_VDIM, s);
}

}  // namespace q35
}  // namespace baloon
