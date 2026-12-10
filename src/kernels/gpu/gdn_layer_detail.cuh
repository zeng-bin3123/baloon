// gdn_layer_detail.cuh — included inside namespace baloon::kg by gdn_layer.cu (only there).
// No kernel is defined here: gdn_layer.cu calls only kernels that pcd027bc02f ported.
// gdn_bf16_gates_kernel and gdn_ssm_norm_kernel are NOT defined here (scope: lose duplicates).
//   gdn_gates        uses fused_gdn_ab  (gdn_ab_kernel,            src/kernels/gpu/gdn_fused.cu)
//   gdn_ssm_norm     uses rms_norm_weighted (rms_norm_weighted_kernel, src/kernels/gpu/ew_ops.cu)
//   gdn_sigmoid_gate uses qsa_gate_apply_f32 (qsa_gate_apply_f32_kernel, src/ilu_qsa_step.cu)
// gdn_bf16_layer.cu with gdn_bf16_layer_detail.cuh is the single GDN layer implementation.

