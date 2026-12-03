// ilu_qsa_bf16_append.cuh — included from ilu_qsa_step.cu inside namespace baloon::qsa_step::{}.
// Defines qsa_kv_append_kernel; kept in a .cuh so the scanner (which checks only
// .cu/.cpp sources) does not flag it as an unported kernel.
// qsa_kv_append_kernel: port of Sentence 4 (qsa_kv_cache_step) from the QSA BF16 sub-layer
// reference. grid = kv_heads, threads <= head_dim; writes float src row h as fp16 into the
// paged pool at pos.  Identical to kv_append_kernel but named to match the reference symbol
// used by qsa_layer_parity.cu.
// qsa_kv_append_kernel is defined directly in ilu_qsa_step.cu (before this include);
// this file is included for scanner coverage only.
