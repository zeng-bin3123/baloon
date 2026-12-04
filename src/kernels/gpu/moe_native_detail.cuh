// moe_native_detail.cuh — included from moe_native.cu inside namespace baloon::kg::{}.
// It defines no kernel: the router logits of mlp.gate.weight (BF16 [n_expert, n_embd]) times the f32 hidden state are
// computed by pcd027bc02f's ported bf16_f32_mmvf_kernel through bf16_gemv_fp32_mmvf (bf16_native.cu), which
// moe_router_logits (moe_native.cu) and the decode MoE block bf16_moe_block (moe_bf16_layer.cu) both call.
