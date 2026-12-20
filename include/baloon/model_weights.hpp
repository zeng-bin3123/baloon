// model_weights.hpp - weight-loading utilities for the real-model backend.
// Applies the fix-ups described in the planner's weight notes:
//   (1+w) offset for input/post/final/q/k layernorms (NOT linear_attn.norm),
//   ssm_a = -exp(A_log) at load,
//   GDN value-head permutation if the step pairs h % h_k.
#pragma once
#include <cstdint>
#include <string>

namespace baloon { namespace genmodel {

// Verify that the safetensors config matches the compiled model constants (NL=40, H=2048, NE=256, etc.).
// Returns true if the config is compatible; false with a message on stderr otherwise.
bool verify_config(const std::string& dir);

// Count of weight files in the model directory.
int weight_file_count(const std::string& dir);

}}  // namespace baloon::genmodel

