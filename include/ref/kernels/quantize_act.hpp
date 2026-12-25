#pragma once
#include <cstdint>
namespace ref { namespace quant {
int quantize_q8_0(const float* x, uint8_t* out, int64_t n, void* stream);
int quantize_q8_0_scaled(const float* x, uint8_t* out, int64_t n, float scale, void* stream);
int quantize_q8_K(const float* x, uint8_t* out, int64_t n, void* stream);
int dequant_q8_0(const uint8_t* in, float* y, int64_t n, void* stream);
int dequant_q8_K(const uint8_t* in, float* y, int64_t n, void* stream);
}}
