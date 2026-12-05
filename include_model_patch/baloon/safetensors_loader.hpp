// include_model_patch/baloon/safetensors_loader.hpp — wrapper that adds sf_group_norm_scale.
// Included before the real header when compiling q35_weights.cpp with -Iinclude_model_patch.
// Uses #include_next to pull in the real safetensors_loader.hpp from include/baloon/.
#pragma once
#include_next "baloon/safetensors_loader.hpp"
namespace baloon {
namespace sf {
// sf_group_norm_scale: 1 if tmpl is a (1+w) zero-centred RMSNorm group, 0 otherwise.
inline int sf_group_norm_scale(const char* tmpl) {
    return sf_group_one_plus_w(tmpl) ? 1 : 0;
}
}  // namespace sf
}  // namespace baloon

