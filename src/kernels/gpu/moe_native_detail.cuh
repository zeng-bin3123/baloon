// moe_native_detail.cuh — included from moe_native.cu inside namespace baloon::kg::{}.
// moe_router_logits_kernel: logits[e] = dot(gate_w[e*n_embd .. (e+1)*n_embd), x[0..n_embd)), the router logits of
// mlp.gate.weight (BF16 [n_expert, n_embd]); 4 experts per 256-thread block (4 waves of 64 lanes each).
// It is launched only by moe_router_logits (moe_native.cu). The MoE block of the decode path, bf16_moe_block
// (moe_bf16_layer.cu), computes the same logits with the ported bf16_gemv_fp32_mmvf.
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
