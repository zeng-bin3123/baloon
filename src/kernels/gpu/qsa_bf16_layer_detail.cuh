// qsa_bf16_layer_detail.cuh — included from qsa_bf16_layer.cu inside namespace baloon::kg::{}.
// Device code of the gated full-attention sub-layer (layers i%4 == 3 and the MTP layer) that
// keeps a kernel of its own. Each kernel ports a pcd027bc02f kernel (see that unit's port map):
// It is the only kernel here: the mRoPE step runs pcd027bc02f's rope through native_rope_apply,
// and the KV append runs the ported qsa_step::kv_append_qsa.

