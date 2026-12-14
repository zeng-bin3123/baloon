// gdn_model_wrappers.cu - host-side C launchers that call the ported multi-token GDN kernels.
// Called from src/model/generate_model.cu without exposing __global__ declarations there.
// The actual kernel bodies are defined in src/kernels/gpu/verify_window_kernels.cu.
#include <cuda_runtime.h>
#include <cstdint>

namespace baloon { namespace vwin {
// Forward declarations of the ported public-name kernels
__global__ void gdn_conv_l2_multi_kernel(const float* x, const float* hist, const float* w, float* out,
                                          int T, int C, int hk, float eps);
__global__ void gdn_ab_multi_kernel(const float* xin, const float* wab, const float* dt, const float* a,
                                     float* gate, float* beta, int D, int hv);
__global__ void gdn_step_norm_multi_kernel(float* state, const float* q, const float* k, const float* v,
                                           const float* gate, const float* beta, const float* nw,
                                           float* out, int T, int hk, int hv, float scale, float eps,
                                           const int32_t* n_keep, int t_out_begin);
}} // namespace baloon::vwin

extern "C" {

void gdn_conv_l2_multi_launch(const float* x, const float* hist, const float* w, float* out,
                               int T, int C, int hk, float eps) {
    int blocks = (int)(((long long)T * C + 255) / 256);
    baloon::vwin::gdn_conv_l2_multi_kernel<<<blocks, 256>>>(x, hist, w, out, T, C, hk, eps);
}

void gdn_ab_multi_launch(const float* xin, const float* wab, const float* dt, const float* a,
                          float* gate, float* beta, int T, int D, int hv) {
    int ab_x = (2 * hv + 7) / 8;
    baloon::vwin::gdn_ab_multi_kernel<<<dim3(ab_x, T), 256>>>(xin, wab, dt, a, gate, beta, D, hv);
}

void gdn_step_norm_multi_launch(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, const float* nw, float* out,
                                 int T, int hk, int hv, float scale, float eps,
                                 const int32_t* n_keep, int t_out_begin) {
    baloon::vwin::gdn_step_norm_multi_kernel<<<hv, 4 * 128>>>(
        state, q, k, v, gate, beta, nw, out, T, hk, hv, scale, eps, n_keep, t_out_begin);
}

} // extern "C"

// =====================================================================================================================
// Gated-delta-net layer of the hybrid checkpoint (layer_types: linear_attention), one call per layer per window.
//
//   gdn_model_layer_forward(weights..., ssm_state, conv_state, xn, x, T, stream):  x += out_proj(GDN(xn)), T tokens.
//
// Geometry of this model (config.json): 16 key heads and 32 value heads of 128, conv channels 8192 = q 2048 | k 2048 |
// v 4096, conv kernel 4, hidden 2048. Value head h reads key head h / 2 (repeat_interleave of q and k over the value heads).
// State, owned by the caller per layer:  ssm_state [128 (key dim)][32 heads][128 (value dim)] f32,
//                                        conv_state [8192 channels][3 taps, oldest first] f32.
// T == 1 runs the single-token kernels of src/kernels/gpu/gdn_fused.cu and gdn_native_pre.cu; 2 <= T runs the window
// kernels of src/kernels/gpu/verify_window_kernels.cu in windows of at most vwin::kMaxT tokens. Both read and write the same
// state, so a prompt may be fed in windows and continued token by token.
// Return: 0 ok, -1 invalid argument (nothing launched), >0 a cudaError_t value.
// =====================================================================================================================
#include <cmath>
#include "baloon/kg_kernels.hpp"
#include "baloon/verify_window_kernels.hpp"

namespace baloon {
namespace gdnm {
namespace {

constexpr int D = 2048;              // hidden size
constexpr int HK = 16;               // linear_num_key_heads
constexpr int HV = 32;               // linear_num_value_heads
constexpr int S = 128;               // linear_key_head_dim == linear_value_head_dim
constexpr int REP = HV / HK;         // value heads per key head
constexpr int KD = HK * S;           // 2048: q width, k width
constexpr int VD = HV * S;           // 4096: v width, z width, output width
constexpr int C = 2 * KD + VD;       // 8192 conv channels
constexpr int DC = 4;                // linear_conv_kernel_dim
constexpr int TW = (int)baloon::vwin::kMaxT;
constexpr float EPS = 1e-6f;                       // rms_norm_eps, and the eps of the q/k L2 norm
constexpr float QSCALE = 0.08838834764831845f;     // 128^-0.5, applied to q
static_assert(HV % HK == 0, "value heads must be a multiple of key heads");
static_assert(S == baloon::vwin::S, "window kernels are built for S = 128");

__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + expf(-v)); }

// 128-thread block sum (no warp shuffles: the wave is 64 lanes on ivcore10, 32 elsewhere).
__device__ __forceinline__ float block_sum_128(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// conv_state [C][3] <-> window history [3][C]
__global__ void hist_from_state_kernel(const float* __restrict__ cs, float* __restrict__ hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
#pragma unroll
    for (int e = 0; e < DC - 1; ++e) hist[(size_t)e * C + c] = cs[(size_t)c * (DC - 1) + e];
}
__global__ void state_from_hist_kernel(const float* __restrict__ hist, float* __restrict__ cs) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
#pragma unroll
    for (int e = 0; e < DC - 1; ++e) cs[(size_t)c * (DC - 1) + e] = hist[(size_t)e * C + c];
}

// bf16 bits -> f32, exactly. The window alpha/beta kernel reads f32: it gets [in_proj_a; in_proj_b] as f32 rows [2*HV][D] and
// the tokens' bf16-rounded xn, so its alpha/beta see the same inputs as the decode path's bf16 gemv.
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t)src[i] << 16);
}
// -exp(A_log): the window alpha/beta kernel multiplies softplus(a + dt_bias) by this.
__global__ void neg_exp_kernel(const float* __restrict__ a_log, float* __restrict__ out) {
    const int i = threadIdx.x;
    if (i < HV) out[i] = -expf(a_log[i]);
}
__global__ void set_i32_kernel(int32_t* p, int32_t v) { *p = v; }

// grid (2*HK + HV, T), 128 threads. Block (h, t) takes one 128-wide head of token t's conv output [T][C]:
//   q or k head: optional SiLU, x * rsqrt(sum x^2 + eps), q also times 128^-0.5, written to the REP value heads that read it
//   v head     : optional SiLU, copied.
// q_e, k_e, v: [T][HV][S].
__global__ void __launch_bounds__(S) split_qkv_kernel(const float* __restrict__ conv_out, float* __restrict__ q_e,
                                                      float* __restrict__ k_e, float* __restrict__ v, int apply_silu) {
    __shared__ float red[S];
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    float val = conv_out[(size_t)t * C + (size_t)h * S + j];
    if (apply_silu) val = silu_f(val);
    if (h < 2 * HK) {
        const float ss = block_sum_128(val * val, red);
        val *= rsqrtf(ss + EPS);
        const bool is_q = h < HK;
        const int kh = is_q ? h : h - HK;
        if (is_q) val *= QSCALE;
        float* dst = is_q ? q_e : k_e;
#pragma unroll
        for (int r = 0; r < REP; ++r) dst[((size_t)t * HV + (size_t)kh * REP + r) * S + j] = val;
    } else {
        v[((size_t)t * HV + (h - 2 * HK)) * S + j] = val;
    }
}

// y [n] gated by z: mode 0 multiplies by silu(z); mode 1 multiplies by z (the decode step kernel already applied sigmoid(z),
// and z * sigmoid(z) == silu(z)).
__global__ void gate_z_kernel(float* __restrict__ y, const float* __restrict__ z, long long n, int mode) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = z[i];
    y[i] *= mode == 0 ? silu_f(g) : g;
}

struct Scratch {
    bool ready = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_in = nullptr, ev_out = nullptr;
    uint16_t *xbf = nullptr, *ybf = nullptr;
    float *mixed = nullptr, *conv_out = nullptr, *z = nullptr, *hist = nullptr;
    float *q_e = nullptr, *k_e = nullptr, *v = nullptr, *g = nullptr, *beta = nullptr, *a_raw = nullptr, *b_raw = nullptr;
    float *wab = nullptr, *neg_exp = nullptr, *y = nullptr, *proj = nullptr, *xr = nullptr;   // xr: bf16-rounded xn [TW][D]
    int32_t* n_keep = nullptr;
};
constexpr int kMaxDevices = 16;
Scratch g_scratch[kMaxDevices];

template <class T> cudaError_t dmalloc(T*& p, size_t count) { return cudaMalloc((void**)&p, count * sizeof(T)); }

cudaError_t scratch_init(Scratch& s) {
    if (s.ready) return cudaSuccess;
    cudaError_t e;
#define GDNM_TRY(x) do { e = (x); if (e != cudaSuccess) return e; } while (0)
    GDNM_TRY(cudaStreamCreate(&s.stream));
    GDNM_TRY(cudaEventCreateWithFlags(&s.ev_in, cudaEventDisableTiming));
    GDNM_TRY(cudaEventCreateWithFlags(&s.ev_out, cudaEventDisableTiming));
    GDNM_TRY(dmalloc(s.xbf, (size_t)TW * D));
    GDNM_TRY(dmalloc(s.ybf, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.mixed, (size_t)TW * C));
    GDNM_TRY(dmalloc(s.conv_out, (size_t)TW * C));
    GDNM_TRY(dmalloc(s.z, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.hist, (size_t)(DC - 1) * C));
    GDNM_TRY(dmalloc(s.q_e, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.k_e, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.v, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.g, (size_t)TW * HV));
    GDNM_TRY(dmalloc(s.beta, (size_t)TW * HV));
    GDNM_TRY(dmalloc(s.a_raw, (size_t)HV));
    GDNM_TRY(dmalloc(s.b_raw, (size_t)HV));
    GDNM_TRY(dmalloc(s.wab, (size_t)2 * HV * D));
    GDNM_TRY(dmalloc(s.xr, (size_t)TW * D));
    GDNM_TRY(dmalloc(s.neg_exp, (size_t)HV));
    GDNM_TRY(dmalloc(s.y, (size_t)TW * VD));
    GDNM_TRY(dmalloc(s.proj, (size_t)TW * D));
    GDNM_TRY(dmalloc(s.n_keep, 1));
#undef GDNM_TRY
    s.ready = true;
    return cudaSuccess;
}

struct Weights {
    const uint16_t *qkv, *z, *a, *b, *out;
    const float *conv, *a_log, *dt_bias, *norm;
};

#define GDNM_CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return (int)e_; } while (0)

// in_proj_qkv and in_proj_z of T tokens by bf16 gemv: xn [T][D] f32 -> mixed [T][C], z [T][VD].
int project_in(const Weights& w, Scratch& sc, const float* xn, int T, cudaStream_t s) {
    GDNM_CK(baloon::kg::f32_to_bf16_bulk(xn, sc.xbf, (long long)T * D, s));
    for (int t = 0; t < T; ++t) {
        GDNM_CK(baloon::kg::bf16_gemv(sc.xbf + (size_t)t * D, w.qkv, sc.mixed + (size_t)t * C, D, C, s));
        GDNM_CK(baloon::kg::bf16_gemv(sc.xbf + (size_t)t * D, w.z, sc.z + (size_t)t * VD, D, VD, s));
    }
    return 0;
}

// out_proj of T tokens' gated output y [T][VD], added to the residual x [T][D].
int project_out(const Weights& w, Scratch& sc, float* x, int T, cudaStream_t s) {
    GDNM_CK(baloon::kg::f32_to_bf16_bulk(sc.y, sc.ybf, (long long)T * VD, s));
    for (int t = 0; t < T; ++t)
        GDNM_CK(baloon::kg::bf16_gemv(sc.ybf + (size_t)t * VD, w.out, sc.proj + (size_t)t * D, VD, D, s));
    GDNM_CK(baloon::kg::add_inplace(x, sc.proj, (long long)T * D, s));
    return 0;
}

// One token: u4decb4e657's single-token kernels.
int decode_token(const Weights& w, Scratch& sc, float* ssm, float* cs, const float* xn, float* x, cudaStream_t s) {
    if (int r = project_in(w, sc, xn, 1, s)) return r;
    // alpha / beta: a = x.in_proj_a, b = x.in_proj_b, then g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    GDNM_CK(baloon::kg::bf16_gemv(sc.xbf, w.a, sc.a_raw, D, HV, s));
    GDNM_CK(baloon::kg::bf16_gemv(sc.xbf, w.b, sc.b_raw, D, HV, s));
    GDNM_CK(baloon::kg::fused_gdn_ab(sc.a_raw, sc.b_raw, w.a_log, w.dt_bias, sc.beta, sc.g, HV, s));
    // causal conv step with SiLU over all 8192 channels; conv_state shifts by one
    GDNM_CK(baloon::kg::native_gdn_conv_silu(cs, sc.mixed, w.conv, sc.conv_out, C, DC, s));
    // per-head L2 norm of q and k, q scale, q/k to the value heads that read them
    split_qkv_kernel<<<dim3(2 * HK + HV, 1), S, 0, s>>>(sc.conv_out, sc.q_e, sc.k_e, sc.v, 0);
    GDNM_CK(cudaGetLastError());
    // delta-rule step + RMSNorm * norm.weight * sigmoid(z); times z gives the silu(z) gate
    GDNM_CK(baloon::kg::fused_gdn_step_norm(ssm, sc.q_e, sc.k_e, sc.v, sc.g, sc.beta, sc.z, w.norm, sc.y, HV, HV, EPS, s));
    gate_z_kernel<<<(VD + 255) / 256, 256, 0, s>>>(sc.y, sc.z, VD, 1);
    GDNM_CK(cudaGetLastError());
    return project_out(w, sc, x, 1, s);
}

// 2 <= T <= kMaxT tokens: u25c78c49e6's window kernels.
int window_tokens(const Weights& w, Scratch& sc, float* ssm, float* cs, const float* xn, float* x, int T, cudaStream_t s) {
    using namespace baloon::vwin;
    if (int r = project_in(w, sc, xn, T, s)) return r;
    // causal conv of the window over [history | x_0..x_{T-1}]
    hist_from_state_kernel<<<(C + 255) / 256, 256, 0, s>>>(cs, sc.hist);
    gdn_conv_l2_multi_kernel<<<(unsigned)(((long long)T * C + 255) / 256), 256, 0, s>>>(sc.mixed, sc.hist, w.conv, sc.conv_out,
                                                                                       T, C, HK, EPS);
    GDNM_CK(cudaGetLastError());
    // history <- the last 3 conv inputs (pre-conv), committed once per window
    set_i32_kernel<<<1, 1, 0, s>>>(sc.n_keep, T);
    if (int r = gdn_conv_commit(sc.mixed, sc.hist, sc.n_keep, T, C, (void*)s)) return r < 0 ? -1 : r;
    state_from_hist_kernel<<<(C + 255) / 256, 256, 0, s>>>(sc.hist, cs);
    // SiLU, per-head L2 norm of q and k, q scale, q/k to the value heads that read them
    split_qkv_kernel<<<dim3(2 * HK + HV, T), S, 0, s>>>(sc.conv_out, sc.q_e, sc.k_e, sc.v, 1);
    GDNM_CK(cudaGetLastError());
    // alpha / beta of every token from f32 [in_proj_a; in_proj_b] and -exp(A_log)
    bf16_to_f32_kernel<<<(HV * D + 255) / 256, 256, 0, s>>>(w.a, sc.wab, (long long)HV * D);
    bf16_to_f32_kernel<<<(HV * D + 255) / 256, 256, 0, s>>>(w.b, sc.wab + (size_t)HV * D, (long long)HV * D);
    // the bf16 xn that project_in made (sc.xbf), back as f32: the decode path's alpha/beta gemv reads exactly these values
    bf16_to_f32_kernel<<<(unsigned)(((long long)T * D + 255) / 256), 256, 0, s>>>(sc.xbf, sc.xr, (long long)T * D);
    neg_exp_kernel<<<1, HV, 0, s>>>(w.a_log, sc.neg_exp);
    gdn_ab_multi_kernel<<<dim3((2 * HV + 7) / 8, T), 256, 0, s>>>(sc.xr, sc.wab, w.dt_bias, sc.neg_exp, sc.g, sc.beta, D, HV);
    GDNM_CK(cudaGetLastError());
    // T delta-rule steps + RMSNorm * norm.weight; state written back after token T-1 (q already carries the scale)
    gdn_step_norm_multi_kernel<<<HV, RG * S, 0, s>>>(ssm, sc.q_e, sc.k_e, sc.v, sc.g, sc.beta, w.norm, sc.y, T, HV, HV, 1.0f,
                                                     EPS, sc.n_keep, 0);
    GDNM_CK(cudaGetLastError());
    gate_z_kernel<<<(unsigned)(((long long)T * VD + 255) / 256), 256, 0, s>>>(sc.y, sc.z, (long long)T * VD, 0);
    GDNM_CK(cudaGetLastError());
    return project_out(w, sc, x, T, s);
}

}  // namespace
}  // namespace gdnm
}  // namespace baloon

extern "C" {

// Floats of one linear-attention layer's recurrent state and conv state.
void gdn_model_state_floats(long long* ssm_floats, long long* conv_floats) {
    using namespace baloon::gdnm;
    if (ssm_floats) *ssm_floats = (long long)S * HV * S;
    if (conv_floats) *conv_floats = (long long)C * (DC - 1);
}

// Zeroes one layer's state (start of a sequence).
int gdn_model_state_reset(float* ssm_state, float* conv_state, void* stream) {
    using namespace baloon::gdnm;
    if (!ssm_state || !conv_state) return -1;
    const cudaStream_t s = (cudaStream_t)stream;
    GDNM_CK(cudaMemsetAsync(ssm_state, 0, sizeof(float) * (size_t)S * HV * S, s));
    GDNM_CK(cudaMemsetAsync(conv_state, 0, sizeof(float) * (size_t)C * (DC - 1), s));
    return 0;
}

// x [T][2048] += out_proj(GDN(xn [T][2048])) for T >= 1 tokens at the layer's next positions. Weights are the layer's
// tensors as stored: bf16 bits for the projections, f32 for conv1d.weight [8192][4], A_log [32], dt_bias [32], norm.weight [128].
// stream null: the work runs on an internal stream ordered after and before the legacy default stream.
int gdn_model_layer_forward(const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
                            const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
                            const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x, int T,
                            void* stream) {
    using namespace baloon::gdnm;
    if (!w_qkv || !w_z || !w_a || !w_b || !w_out || !conv_w || !a_log || !dt_bias || !norm_w || !ssm_state || !conv_state ||
        !xn || !x || T < 1)
        return -1;
    int dev = 0;
    GDNM_CK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= kMaxDevices) return -1;
    Scratch& sc = g_scratch[dev];
    GDNM_CK(scratch_init(sc));
    const Weights w{w_qkv, w_z, w_a, w_b, w_out, conv_w, a_log, dt_bias, norm_w};
    cudaStream_t s = (cudaStream_t)stream;
    const bool own = s == nullptr;   // the native_gdn_* launchers refuse the null stream
    if (own) {
        s = sc.stream;
        GDNM_CK(cudaEventRecord(sc.ev_in, 0));
        GDNM_CK(cudaStreamWaitEvent(s, sc.ev_in, 0));
    }
    int r = 0;
    for (int t0 = 0; t0 < T && r == 0;) {
        const int n = T - t0 >= TW ? TW : T - t0;
        const float* xt = xn + (size_t)t0 * D;
        float* yt = x + (size_t)t0 * D;
        r = n == 1 ? decode_token(w, sc, ssm_state, conv_state, xt, yt, s)
                   : window_tokens(w, sc, ssm_state, conv_state, xt, yt, n, s);
        t0 += n;
    }
    if (own) {
        GDNM_CK(cudaEventRecord(sc.ev_out, s));
        GDNM_CK(cudaStreamWaitEvent(0, sc.ev_out, 0));
    }
    return r;
}

}  // extern "C"
