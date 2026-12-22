// model_weights.hpp - weight-loading entry points of the real-model backend, over the weights part (src/model/qwen35_weights.*).
//   verify_config     opens MODEL_DIR/config.json and every *.safetensors header and checks every text-path tensor group
//                     (exact name, BF16, measured shape) without touching a device.
//   load_text_weights uploads the text path (visual.* and mtp.* skipped) with the load-time transforms applied:
//                     1+w as f32 for input/post/final/q/k norms (NOT linear_attn.norm), -exp(A_log) as f32.
#pragma once
#include <cstdint>
#include <string>

namespace baloon {
namespace qwen35 { struct ModelWeights; struct LoadOptions; }
namespace genmodel {

// True when config.json parses and every text-path group of the checkpoint is present with its measured shape; otherwise
// false with the first offending key or tensor on stderr.
bool verify_config(const std::string& dir);

// Count of *.safetensors files in the model directory.
int weight_file_count(const std::string& dir);

// qwen35::load_weights; a LoadOptions that names no GDN step pairing gets the GDN part's (h_k = linear_num_value_heads,
// hence no value-head permutation). On failure prints the reason on stderr and returns false with nothing left allocated.
bool load_text_weights(const std::string& dir, const qwen35::LoadOptions& opt, qwen35::ModelWeights& mw);

}  // namespace genmodel
}  // namespace baloon
