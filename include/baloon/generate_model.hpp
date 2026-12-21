// generate_model.hpp - real-model backend API.
// init()  loads the safetensors checkpoint from DIR and allocates GPU state for up to maxctx tokens.
// reset() zeroes the GDN recurrence state and KV cache.
// step()  runs one forward pass for token TOK at position POS and returns the greedy next-token id.
// batch() runs the forward pass for N tokens starting at position P0; if logits != nullptr, writes VOC floats.
#pragma once
#include <string>
#include <vector>

namespace baloon { namespace genmodel {
void init(const std::string& dir, int maxctx);
void reset();
int step(int tok, int pos);
void batch(const int* toks, int n, int p0, std::vector<float>* logits);
}}  // namespace baloon::genmodel

