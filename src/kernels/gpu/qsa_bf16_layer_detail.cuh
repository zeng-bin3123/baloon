// qsa_bf16_layer_detail.cuh — formerly the full-attention sub-layer's own per-head norm and rotary
// kernels (qsa_bf16_qk_norm_kernel, qsa_mrope_step_kernel). They duplicated pcd027bc02f kernels and
// are removed: qsa_bf16_qk_norm and qsa_mrope_step in qsa_bf16_layer.cu now launch the ported
// weighted_rms_norm (native_gr_rms_norm_weighted, src/kernels/gpu/gr_native_norm.cu) and
// rope_neox_kernel (build_rope_table + rope_neox_apply, src/kernels/gpu/rope_core.cu).
// This header defines nothing.
