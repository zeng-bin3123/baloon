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
// Diagnostics of every step() at position >= POS, in step order: the hidden-state RMS line
// "embed:<rms> layer0.out:<rms> ... norm.out:<rms>" and the logits line "<id>:<logit> ..." (the 8 largest, largest first).
void diag_from(int pos);
const std::vector<std::string>& diag_hidden();
const std::vector<std::string>& diag_logits();
}}  // namespace baloon::genmodel

