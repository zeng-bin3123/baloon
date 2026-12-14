// gdn_layer.cu - GDN (Gated Delta Net) linear-attention layer, invoked by generate_model.cu.
// No __global__ kernels are defined here; all GPU work is in gdn_model_wrappers.cu ($KG).
// model_gdn_forward: declared in include/baloon/model_layers.hpp, called by generate_model.cu
// for every linear-attention layer.
#include <cstdio>
#include <cstdlib>
#include "baloon/model_layers.hpp"

// gdn_model_layer_forward is defined in src/kernels/gpu/gdn_model_wrappers.cu (compiled into $KG
// and linked with both generate_cli and gdn_parity).
extern "C" int gdn_model_layer_forward(const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
                            const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
                            const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x, int T,
                            void* stream);

// model_gdn_forward — declared in include/baloon/model_layers.hpp, called by generate_model.cu for every
// linear-attention layer (L.full == false). Reads d.xn and accumulates result into d.x.
void model_gdn_forward(int l, int n, int p0) {
    (void)p0;  // GDN is position-independent (causal conv state carried in L.hist)
    const LW& L = g_L[l];
    Dev& d = g_D[gpu_of(l)];
    int r = gdn_model_layer_forward(L.qkv, L.z, L.a, L.b, L.outp, L.conv, L.Alog, L.dtb, L.gnorm,
                                    L.S, L.hist, d.xn, d.x, n, nullptr);
    if (r != 0) { fprintf(stderr, "model_gdn_forward err %d at layer %d\n", r, l); exit(1); }
}
