#pragma once
#include <cstdint>
namespace ref { namespace kern {
int s2_gemv(const uint8_t* w, const float* x, float* y, int n_in, int n_out, void* stream);
}}
