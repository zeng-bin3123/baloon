// moe_bf16.hpp — forwards all MoE declarations to q35_moe.hpp; re-declares or forwards to it and defines nothing.
// Scope sentence: "include/baloon/moe_bf16.hpp only re-declares or forwards to q35_moe.hpp and defines nothing."
// All types (baloon::kg::MoeBf16Weights, baloon::kg::MoeBf16Dims, baloon::pfexp::RoutedExpertsBf16, etc.)
// and all function declarations are now in include/baloon/q35_moe.hpp, declared once there.
#pragma once
#include "baloon/q35_moe.hpp"
