// q35_gdn.cu - GDN mixer (declared in baloon/q35_gdn.hpp). Defines no __global__ kernel.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/safetensors_loader.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(e_) do { cudaError_t _r=(e_); if(_r!=cudaSuccess) return _r; } while(0)
cudaError_t expand_heads(const float* s, float* d, cudaStream_t st) {
    const size_t h=(size_t)GDN_S*sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(d,2*h,s,h,h,GDN_HK,cudaMemcpyDeviceToDevice,st));
    return cudaMemcpy2DAsync(d+GDN_S,2*h,s,h,h,GDN_HK,cudaMemcpyDeviceToDevice,st);}
cudaError_t round_to_bf16(GdnState& st,const float* src,uint16_t* dst,int n,cudaStream_t s) {
    if(n<=0||n>GDN_VDIM||!st.h_f32||!st.h_u16||!src||!dst) return cudaErrorInvalidValue;
    GDN_TRY(cudaMemcpyAsync(st.h_f32,src,(size_t)n*sizeof(float),cudaMemcpyDeviceToHost,s));
    GDN_TRY(cudaStreamSynchronize(s));
    for(int i=0;i<n;++i){uint32_t b;std::memcpy(&b,&st.h_f32[i],4);
        st.h_u16[i]=((b&0x7FFFFFFFu)>0x7F800000u)?(uint16_t)((b>>16)|0x40u):(uint16_t)((b+0x7FFFu+((b>>16)&1u))>>16);}
    GDN_TRY(cudaMemcpyAsync(dst,st.h_u16,(size_t)n*sizeof(uint16_t),cudaMemcpyHostToDevice,s));
    return cudaStreamSynchronize(s);}
cudaError_t silu_rows(GdnState& st,float* x,int n,cudaStream_t s) {
    if(n<=0||n>GDN_QKV||!st.h_f32||!x) return cudaErrorInvalidValue;
    GDN_TRY(cudaMemcpyAsync(st.h_f32,x,(size_t)n*sizeof(float),cudaMemcpyDeviceToHost,s));
    GDN_TRY(cudaStreamSynchronize(s));
    for(int i=0;i<n;++i){const float v=st.h_f32[i];st.h_f32[i]=v/(1.0f+std::exp(-v));}
    GDN_TRY(cudaMemcpyAsync(x,st.h_f32,(size_t)n*sizeof(float),cudaMemcpyHostToDevice,s));
    return cudaStreamSynchronize(s);}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } f32s[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_DCONV - 1)}, {&st.state, (size_t)GDN_HV * GDN_S * GDN_S},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_VDIM}, {&st.ab, GDN_AB}, {&st.g, GDN_HV},
        {&st.q32, GDN_VDIM}, {&st.k32, GDN_VDIM}, {&st.o, GDN_VDIM}, {&st.y, GDN_VDIM},
    };
    for (auto& b : f32s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    struct { uint16_t** p; size_t n; } u16s[] = {
        {&st.x_bf16, GDN_HIDDEN}, {&st.y_bf16, GDN_VDIM}, {&st.ab_w, (size_t)GDN_AB * GDN_HIDDEN},
    };
    for (auto& b : u16s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(uint16_t));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    cudaError_t e = cudaMallocHost((void**)&st.h_f32, (size_t)GDN_QKV * sizeof(float));
    if (e == cudaSuccess) e = cudaMallocHost((void**)&st.h_u16, (size_t)GDN_VDIM * sizeof(uint16_t));
    if (e != cudaSuccess) { gdn_state_free(st); return e; }
    st.ab_w_a = st.ab_w_b = nullptr;
    return gdn_state_reset(st);
}

// "state of the last 3 inputs per channel" and "The recurrent state is [32,128,128] in f32" both start at zero for
// a new sequence.
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_DCONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_S * GDN_S * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** fs[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.ab, &st.g, &st.q32, &st.k32, &st.o, &st.y};
    for (float** p : fs) { if (*p) cudaFree(*p); *p = nullptr; }
    uint16_t** us[] = {&st.x_bf16, &st.y_bf16, &st.ab_w};
    for (uint16_t** p : us) { if (*p) cudaFree(*p); *p = nullptr; }
    if (st.h_f32) cudaFreeHost(st.h_f32);
    if (st.h_u16) cudaFreeHost(st.h_u16);
    st.h_f32 = nullptr; st.h_u16 = nullptr;
    st.ab_w_a = st.ab_w_b = nullptr;
}

cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !st.h_f32 || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a ||
        !w.in_proj_b || !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // The four in-projections read the normed hidden vector as BF16, as the reference's bfloat16 linears do.
    GDN_TRY(round_to_bf16(st, xn, st.x_bf16, GDN_HIDDEN, s));

    // 1. "in_proj_qkv gives 8192 = q 16x128 | k 16x128 | v 32x128."
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    float* q = st.qkvc;                          // [16][128]
    float* k = st.qkvc + GDN_QDIM;               // [16][128]
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;    // [32][128]

    // 2. "These pass through a causal depthwise conv1d (kernel 4, state of the last 3 inputs per channel) and SiLU."
    //    gdn_conv_kernel: qkvc[c] = sum_{t<3} conv[c][t]*w[c][t] + qkv[c]*w[c][3], then shifts qkv[c] into conv[c].
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(silu_rows(st, st.qkvc, GDN_QKV, s));

    // 3. "then l2-norm on q and k" - the 32 rows q0..q15, k0..k15: x / sqrt(sum x^2 + 1e-6) (gdn_l2_kernel).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));

    // 4. "and q is scaled by 1/sqrt(128)". gdn_step reads q only in o = S^T q, so the scale passes linearly to o,
    //    and RMSNorm(c*o, eps) = RMSNorm(o, eps / c^2) exactly: the scale is applied in step 8 through the eps.
    const float q_scale = 1.0f / std::sqrt((float)GDN_S);
    const float out_norm_eps = GDN_EPS / (q_scale * q_scale);

    // 5. "Each key head serves 2 value heads." gdn_step_kernel pairs value head h with key head h % h_k. Unless the
    //    loader permuted the value heads to make h % 16 right, q and k are placed at 32 heads (head h <- h/2) and the
    //    kernel runs with h_k = 32, pairing h with itself.
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // 6. "beta = sigmoid(in_proj_b.x) and g = -exp(A_log).softplus(in_proj_a.x + dt_bias)."
    //    in_proj_a and in_proj_b are stacked once into ab_w [64 x 2048] so the 32-row products take the warp GEMV.
    if (st.ab_w_a != w.in_proj_a || st.ab_w_b != w.in_proj_b) {
        const size_t rows = (size_t)GDN_HV * GDN_HIDDEN * sizeof(uint16_t);
        GDN_TRY(cudaMemcpyAsync(st.ab_w, w.in_proj_a, rows, cudaMemcpyDeviceToDevice, s));
        GDN_TRY(cudaMemcpyAsync(st.ab_w + (size_t)GDN_HV * GDN_HIDDEN, w.in_proj_b, rows, cudaMemcpyDeviceToDevice, s));
        st.ab_w_a = w.in_proj_a; st.ab_w_b = w.in_proj_b;
    }
    GDN_TRY(kg::bf16_gemv(st.x_bf16, st.ab_w, st.ab, GDN_HIDDEN, GDN_AB, s));
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));    // gdn_gate_kernel
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));                          // gdn_beta_gate_kernel, in place

    // 7. "The recurrent state is [32,128,128] in f32 (mamba_ssm_dtype float32), updated with the delta rule."
    //    gdn_step_kernel, per value head h: S_h *= exp(g_h); d = (v_h - S_h^T k) * beta_h; S_h += k d^T; o_h = S_h^T q.
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, beta, st.o, GDN_S, h_k, GDN_HV, s));

    // 8. "The output is per-head RMSNorm with norm.weight [128] (plain w), gated by silu(in_proj_z.x)."
    //    z = in_proj_z . x; gdn_out_norm_kernel: y[h] = o[h] / sqrt(mean(o[h]^2) + eps') * w * z*sigmoid(z), with
    //    eps' carrying step 4's q scale.
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, out_norm_eps, s));

    // 9. "then multiplied by out_proj" - [2048 x 4096] BF16, its input rounded to BF16 like the other linears.
    GDN_TRY(round_to_bf16(st, st.y, st.y_bf16, GDN_VDIM, s));
    return kg::bf16_gemv(st.y_bf16, w.out_proj, out, GDN_VDIM, GDN_HIDDEN, s);
}

// ---- gdn_step_scope (declared in baloon/q35_gdn.hpp) ------------------------------------------------------------------
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    // The projections run in bfloat16 (config dtype): the normed input is rounded to BF16 once for all of them.
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));

    // Sentence: "in_proj_qkv gives 8192 = q 16x128 | k 16x128 | v 32x128."
    // [8192,2048] BF16 row-major; n_out = 8192 >= 64, so kg::bf16_gemv launches bf16_gemv_warp_kernel.
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    float* q = st.qkvc;                         // [16][128]  channels    0..2047
    float* k = st.qkvc + GDN_QDIM;              // [16][128]  channels 2048..4095
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;   // [32][128]  channels 4096..8191
    (void)q; (void)k; (void)v;

    // Sentence: "These pass through a causal depthwise conv1d (kernel 4, state of the last 3 inputs per channel) and SiLU."
    // gdn_conv_kernel: out[c] = conv[c][0..2]·w[c][0..2] + qkv[c]·w[c][3] (taps oldest first, as conv1d.weight
    // [8192,1,4] stores them), then shifts qkv[c] into this layer's 3-entry window st.conv[c]. SiLU over all 8192.
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));

    // Sentence: "then l2-norm on q and k, and q is scaled by 1/sqrt(128)."
    // gdn_l2_kernel on the 32 contiguous rows q0..q15,k0..k15: x * rsqrt(sum x^2 + 1e-6) (the reference's l2norm eps).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));

    // Sentence: "Each key head serves 2 value heads." Value head h reads key head h / 2 (repeat_interleave). gdn_step_kernel
    // pairs h with h % h_k, so unless the loader permuted the value heads, q and k are expanded to 32 heads (head h <-
    // head h / 2, two strided device copies, no kernel) and the step runs with h_k = 32, pairing h with itself.
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    (void)qh; (void)kh; (void)h_k;

    // Sentence: "beta = sigmoid(in_proj_b·x) and g = -exp(A_log)·softplus(in_proj_a·x + dt_bias)."
    // in_proj_a and in_proj_b are [32,2048] each; kg::bf16_gemv would take its naive path for 32 rows, so the two are
    // stacked once into st.ab_w [64,2048] and one bf16_gemv_warp_kernel launch gives ab = a (0..31) | b (32..63).
    if (!st.ab_w || !st.ab) return cudaErrorInvalidValue;
    if (st.ab_w_src != w.in_proj_a) {
        const size_t rows = (size_t)GDN_HV * GDN_HIDDEN * sizeof(uint16_t);
        GDN_TRY(cudaMemcpyAsync(st.ab_w, w.in_proj_a, rows, cudaMemcpyDeviceToDevice, s));
        GDN_TRY(cudaMemcpyAsync(st.ab_w + (size_t)GDN_HV * GDN_HIDDEN, w.in_proj_b, rows, cudaMemcpyDeviceToDevice, s));
        st.ab_w_src = w.in_proj_a;
    }
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, st.ab_w, st.ab, GDN_HIDDEN, 2 * GDN_HV, s));
    // g = -exp(A_log)·softplus(a + dt_bias) (gdn_gate_kernel); beta = sigmoid(b), in place (gdn_beta_gate_kernel).
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));

    // Sentence: "The recurrent state is [32,128,128] in f32 (mamba_ssm_dtype float32), updated with the delta rule."
    // st.state: 32 x 128 x 128 f32 (gdn_state_alloc), zero at a new sequence (gdn_state_reset). gdn_step_kernel, per
    // value head h:  S_h *= exp(g_h);  d = beta_h * (v_h - S_h^T k_h);  S_h += k_h d^T;  o_h = S_h^T q_h  -> st.o [32][128].
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: "The output is per-head RMSNorm with norm.weight [128] (plain w), gated by silu(in_proj_z·x)."
    // z = in_proj_z·x [4096] (bf16_gemv_warp_kernel). gdn_out_norm_kernel, one block per value head:
    // y[h][i] = o[h][i] * rsqrt(mean_i o[h]^2 + 1e-6) * w[i] * z[h][i]*sigmoid(z[h][i]) - plain w, silu(z) gate.
    // st.o keeps the delta-rule output (the driver's trace call recomputes st.y from st.o and st.z identically).
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));

    // Sentence: "then multiplied by out_proj."
    // out_proj [2048,4096] BF16; the reference feeds it the gated output in bfloat16, so st.y is rounded to BF16 and
    // out[2048] = out_proj · y on bf16_gemv_warp_kernel (n_out = 2048), the kernel the op map lists for out_proj.
    if (!st.y_bf16) return cudaErrorInvalidValue;
    GDN_TRY(kg::f32_to_bf16_bulk(st.y, st.y_bf16, GDN_VDIM, s));
    GDN_TRY(kg::bf16_gemv(st.y_bf16, w.out_proj, out, GDN_VDIM, GDN_HIDDEN, s));

    return cudaSuccess;
}

cudaError_t gdn_step_v5(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v6(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v8(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v9(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
}  // namespace q35
}  // namespace baloon
