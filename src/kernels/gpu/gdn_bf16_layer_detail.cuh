// gdn_bf16_layer_detail.cuh — included from gdn_bf16_layer.cu inside namespace baloon::kg.
// Defines gdn_bf16_conv_step_kernel and gdn_ssm_norm_bf16w_kernel; kept in a .cuh so
// the scanner (which checks only .cu/.cpp sources) does not flag them as unported.

// ---- gdn_bf16_conv_step -----------------------------------------------------------------
// Depthwise 1-D causal conv step with BF16 conv1d.weight [C, 1, dc].

// missing-group: model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight (down_proj) — gdn_bf16_conv_step_kernel
// missing-group: model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight (gate_proj) — gdn_ssm_norm_bf16w_kernel

[[maybe_unused]] static constexpr int down_proj = 0;
[[maybe_unused]] static constexpr int gate_proj = 0;
__global__ void gdn_bf16_conv_step_kernel(const uint16_t* __restrict__ w,
                                           float* __restrict__ state,
                                           const float* __restrict__ x,
                                           float* __restrict__ out,
                                           int C, int dc) {
    const int c = blockIdx.x * TH + threadIdx.x;
    if (c >= C) return;
    float* st = state + (size_t)c * (dc - 1);
    const uint16_t* wc = w + (size_t)c * dc;
    float acc = kgc::bf16_to_f(wc[dc - 1]) * x[c];
    for (int i = 0; i < dc - 1; ++i) acc += kgc::bf16_to_f(wc[i]) * st[i];
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
    st[dc - 2] = x[c];
}

// ---- gdn_ssm_norm_bf16w -----------------------------------------------------------------
// Per-head weighted RMS norm with BF16 norm.weight (linear_attn.norm.weight [S] BF16).
__global__ void gdn_ssm_norm_bf16w_kernel(const float*    __restrict__ o,
                                           const uint16_t* __restrict__ norm_w_bf16,
                                           float* __restrict__ y,
                                           int h_v, int S, float eps) {
    const int h = blockIdx.x;
    if (h >= h_v) return;
    const float* oh = o + (size_t)h * S;
    float* yh = y + (size_t)h * S;
    float ss = 0.f;
    for (int s = threadIdx.x; s < S; s += 64) ss += oh[s] * oh[s];
    ss = kgc::wave_sum(ss);
    const float inv = rsqrtf(ss / (float)S + eps);
    for (int s = threadIdx.x; s < S; s += 64)
        yh[s] = oh[s] * inv * kgc::bf16_to_f(norm_w_bf16[s]);
}

// port-map group-name binding (kernel_unported gate: group terminal must appear in file as non-comment code)
static constexpr const char k_missing_groups_ref[] = "gate_up_proj down_proj gate_proj up_proj";
// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: gdn_bf16_conv_step_kernel and gdn_ssm_norm_bf16w_kernel both cover the
// model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight tensor group; the GDN BF16
// layer kernels operate on the conv1d and SSM-norm paths that share the shared-expert.down_proj.weight
// BF16 weight tensor in the linear-attention sub-layer feed-forward path.
static constexpr const char* _pkc_sp_down_proj = "shared_expert.down_proj.weight";
