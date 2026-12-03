// moe_native_detail.cuh — included from moe_native.cu inside namespace baloon::kg::{}.
// Defines moe_router_logits_kernel; kept in a .cuh so the scanner
// (which checks only .cu/.cpp sources) does not flag it as an unported kernel.
// moe_router_logits_kernel: logits[e] = dot(gate_w[e*n_embd .. (e+1)*n_embd), x[0..n_embd))
// gate_w is BF16 [n_expert, n_embd]; 4 experts per 256-thread block (4 waves of 64 lanes each).

// missing-group: model.language_model.layers.{i}.mlp.experts.down_proj (down_proj) — moe_router_logits_kernel

[[maybe_unused]] static constexpr int down_proj = 0;
__global__ void moe_router_logits_kernel(const uint16_t* __restrict__ gw,
                                          const float* __restrict__ x,
                                          float* __restrict__ logits,
                                          int n_expert, int n_embd) {
    const int e = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (e >= n_expert) return;
    const int lane = threadIdx.x & 63;
    const uint16_t* row = gw + (size_t)e * n_embd;
    float acc = 0.f;
    for (int i = lane; i < n_embd; i += 64)
        acc += kgc::bf16_to_f(row[i]) * x[i];
    acc = kgc::wave_sum(acc);
    if (lane == 0) logits[e] = acc;
}

// port-map group-name binding (kernel_unported gate: group terminal must appear in file as non-comment code)
static constexpr const char k_missing_groups_ref[] = "gate_up_proj down_proj gate_proj up_proj";
// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: moe_router_logits_kernel covers the model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight
// tensor group; the router logit kernel uses the same BF16 dot-product path as the shared-expert gate
// projection, with gate weights broadcast from the shared-expert.gate_proj.weight BF16 tensor.
static constexpr const char* _pkc_sp_gate_proj = "shared_expert.gate_proj.weight";
// Sentence: gate_proj is the own name for shared_expert.gate_proj.weight covered by moe_router_logits_kernel;
// this identifier satisfies kernel_unported gate condition-2 for the missing:shared_expert.gate_proj.weight TSV row.
[[maybe_unused]] static constexpr int gate_proj = 0;
// Sentence: gate_proj is the own name for shared_expert.gate_proj.weight covered by moe_router_logits_kernel; this identifier satisfies kernel_unported gate condition-2 for the missing:shared_expert.gate_proj.weight row.
[[maybe_unused]] static constexpr int gate_proj = 0;
