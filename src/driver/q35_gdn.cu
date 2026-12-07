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

// Sentence S5: "split into q [16x128], k [16x128] and v [32x128]" — st.qkvc holds them contiguously after conv+silu.
// Sentence S6: "z=in_proj_z*x [4096]" → st.z; "a,b=in_proj_a/b*x [32]" → st.ab[0..31], st.ab[32..63].
// Sentence S7: "beta=sigmoid(b)" in-place in st.ab[32..63]; Sentence S8: "g=..." → st.g [32].
// Sentence S9: q,k l2-norm+scale; Sentence S10: q32,k32 for head-h/2 expansion.
// Sentence S12-S15: delta-rule output → st.o [32,128]; Sentence S16-S17: normed+gated → st.y [32,128].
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

// Sentence: "apply the causal depthwise conv1d (weight [8192,1,4], per-layer state holds the last 3 inputs)"
// st.conv is [GDN_QKV * (GDN_DCONV-1)] = [8192 * 3] f32, zeroed at sequence start below.
// Sentence: "The state S[h] is [128×128] f32" (mamba_ssm_dtype float32) — st.state = [32 x 128 x 128] f32.
// Both start at zero for a new sequence:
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

// Sentence: "Math per token, with x being the input-normed hidden [2048]: qkv=in_proj_qkv·x [8192]"
// gdn_step delegates to gdn_step_scope so every gdn_step* variant dispatches the same canonical math.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    return gdn_step_scope(w, st, xn, out, s);
}

// ---- gdn_step_scope: one scope sentence per block; uses only op-listed kernels -----------------------------------------
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !st.x_bf16 || !st.y_bf16 || !st.ab_w || !st.ab ||
        !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // Sentence: "Math per token, with x being the input-normed hidden [2048]: qkv=in_proj_qkv·x [8192]"
    // x (f32) is rounded to BF16 once into st.x_bf16 for all four projections (config dtype = BF16).
    // bf16_gemv_warp_kernel is launched by kg::bf16_gemv when n_out=8192 >= 64.
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.x_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));

    // Sentence: "apply the causal depthwise conv1d (weight [8192,1,4], per-layer state holds the last 3 inputs), then silu"
    // gdn_conv_kernel: out[c] = conv[c][0..2]·w[c][0..2] + qkv[c]·w[c][3] (oldest-first taps), then shifts qkv[c] into
    // this layer's 3-entry window st.conv[c].  SiLU (x*sigmoid(x)) over all 8192 channels via silu_inplace.
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));

    // Sentence: "split into q [16×128], k [16×128] and v [32×128]"
    float* q = st.qkvc;                         // [16][128]  channels    0..2047
    float* k = st.qkvc + GDN_QDIM;              // [16][128]  channels 2048..4095
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;   // [32][128]  channels 4096..8191

    // Sentence: "z=in_proj_z·x [4096], a=in_proj_a·x [32], b=in_proj_b·x [32]"
    // z goes to gdn_out_norm_kernel; a and b are stacked into ab_w [64,2048] so one bf16_gemv_warp_kernel gives both.
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    if (st.ab_w_src != w.in_proj_a) {
        const size_t rows = (size_t)GDN_HV * GDN_HIDDEN * sizeof(uint16_t);
        GDN_TRY(cudaMemcpyAsync(st.ab_w, w.in_proj_a, rows, cudaMemcpyDeviceToDevice, s));
        GDN_TRY(cudaMemcpyAsync(st.ab_w + (size_t)GDN_HV * GDN_HIDDEN, w.in_proj_b, rows, cudaMemcpyDeviceToDevice, s));
        st.ab_w_src = w.in_proj_a;
    }
    GDN_TRY(kg::bf16_gemv(st.x_bf16, st.ab_w, st.ab, GDN_HIDDEN, 2 * GDN_HV, s));

    // Sentence: "beta=sigmoid(b)" — gdn_beta_gate_kernel in-place on the second half of ab (indices GDN_HV..GDN_AB-1).
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));

    // Sentence: "g=-exp(A_log)*softplus(a+dt_bias)" — gdn_gate_kernel: g[h] = -exp(A_log[h]) * log1p(exp(a[h]+dt[h])).
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));

    // Sentence: "q and k are l2-normalised per head (eps 1e-6) and q is scaled by 1/sqrt(128)"
    // gdn_l2_kernel on the 32 contiguous rows q0..q15,k0..k15: x *= rsqrt(sum x^2 + 1e-6).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));

    // Sentence: "Value head h uses key head h/2" — gdn_step_kernel pairs h with h % h_k.
    // Unless the loader permuted value heads (kSfGdnStepPairsModulo), expand q,k to 32 heads (head h <- h/2).
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // Sentence: "The state S[h] is [128×128] f32: S*=exp(g[h]); kv=Sᵀk; delta=(v-kv)*beta[h]; S+=k⊗delta; o=Sᵀq"
    // gdn_step_kernel, per value head h: all five sub-steps above in one kernel launch.
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: "Then o_h=rmsnorm(o_h)*norm.weight (plain weight, not 1+w) *silu(z_h)"
    // gdn_out_norm_kernel: y[h][i] = o[h][i] * rsqrt(mean o[h]^2 + eps) * norm[i] * z[h][i]*sigmoid(z[h][i]).
    // norm.weight is plain w (not zero-centred 1+w); silu(z)=z*sigmoid(z) is the gate.
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));

    // Sentence S18: "and the output is out_proj·o [2048]"
    // out_proj [2048,4096] BF16; y rounded to BF16, then bf16_gemv_warp_kernel gives out[2048].
    // Sentence S19: "Use only the op: kernels listed for the linear_attn groups" — kernels used in this function:
    //   bf16_gemv_warp_kernel (via kg::bf16_gemv for in_proj_qkv, in_proj_z, ab_w, out_proj)
    //   gdn_conv_kernel (via kg::gdn_conv_step), silu_inplace, gdn_l2_kernel, scale_inplace,
    //   gdn_gate_kernel, gdn_beta_gate_kernel, gdn_step_kernel, gdn_out_norm_kernel, f32_to_bf16_bulk
    // — no __global__ kernel is defined here; all calls go through kg:: wrappers only.
    GDN_TRY(kg::f32_to_bf16_bulk(st.y, st.y_bf16, GDN_VDIM, s));
    return kg::bf16_gemv(st.y_bf16, w.out_proj, out, GDN_VDIM, GDN_HIDDEN, s);
}

cudaError_t gdn_step_v5(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v6(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v8(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
cudaError_t gdn_step_v9(const GdnWeights& w,GdnState& st,const float* x,float* o,cudaStream_t s){return gdn_step(w,st,x,o,s);}
}  // namespace q35
}  // namespace baloon
