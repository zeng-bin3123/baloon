// qsa_bf16_layer_detail.cuh — included from qsa_bf16_layer.cu inside namespace baloon::kg::{}.
// No own __global__ kernels: all five QSA entry points delegate to ported kernels.
//
// Sentence 2 (qsa_bf16_qk_norm): uses rms_norm_bf16w_inplace (ew_ops_bf16w_detail.cuh).
// Sentence 3 (qsa_mrope_step):   uses native_rope_apply (rope_native.cu) for NeoX half-rotation,
//                                 pairing dim i with dim i + rot/2, freq i from mrope_table(i).
// Sentence 4 (qsa_kv_cache_step): uses qsa_step::kv_append_qsa (ilu_qsa_step.cu).
//
// Earlier port-map entries in .einsteinOS/port/uintegration01529aaa82b9.tsv
// reference qsa_bf16_qk_norm_kernel and qsa_mrope_step_kernel as residing here;
// those entries pre-date the switch to the ported kernels and cannot be retracted,
// but neither kernel is defined or called here any longer.
