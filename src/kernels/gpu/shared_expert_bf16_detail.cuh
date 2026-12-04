// shared_expert_bf16_detail.cuh — shared expert BF16 path detail (uintegration01529aaa82b9).
// The shared expert of the MoE block uses only ported kernels from shared_expert_k.cu:
//   mlp.shared_expert.gate_proj.weight → bf16_gemv_fp32_mmvf (bf16_native.cu, pcd027bc02f)
//   mlp.shared_expert.up_proj.weight   → bf16_gemv_fp32_mmvf (bf16_native.cu, pcd027bc02f)
//   mlp.shared_expert.down_proj.weight → bf16_gemv_fp32_mmvf (bf16_native.cu, pcd027bc02f)
//   SwiGLU activation                  → swiglu_kernel (shared_expert_k.cu, pcd027bc02f)
//   mlp.shared_expert_gate.weight      → scalar_gate_kernel (shared_expert_k.cu, pcd027bc02f)
// No rows_dot_kernel is defined here; the BF16 shared expert GEMVs go through
// bf16_gemv_fp32_mmvf which is already counted by pcd027bc02f's port map rows.
// The gate is applied by the ported scalar_gate_kernel in shared_expert_k.cu.

