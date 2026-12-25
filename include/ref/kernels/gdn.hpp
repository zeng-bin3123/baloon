#pragma once
#include <cstdint>
namespace ref { namespace kern {
struct GdnShapes { int S = 128; int h_k = 16; int h_v = 48; };
int gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* o, int S, int h_k, int h_v, void* stream);
int gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int channels, int d_conv, void* stream);
int gdn_l2_norm(float* x, int rows, int cols, float eps, void* stream);
int gdn_beta_gate(float* beta, int n, void* stream);
int gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int h_v, int S, float eps, void* stream);
}}
