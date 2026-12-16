// model_backend.cpp - host-compiled (standard C++ ABI) implementation of baloon::model_backend.
// Calls extern "C" bridge functions from generate_model.cu (which has CUDA device code).
// This file is compiled with the HOST C++ compiler (not CUDA) so baloon::model_backend::*
// symbols have standard Itanium ABI mangling, matching what generate_cli.cpp expects.
#include "baloon/generate_driver.hpp"
#include <vector>
#include <cstring>

// Forward declarations of extern "C" bridges defined in generate_model.cu
extern "C" {
    void gen_mb_load_(const char* dir, int maxctx);
    void gen_mb_reset_();
    void gen_mb_fwd_(const int* toks, int n, int p0, void* lv);
    int  gen_mb_vocab_();
}

namespace baloon { namespace model_backend {

void load(const std::string& dir, int maxctx) {
    gen_mb_load_(dir.c_str(), maxctx);
}

void reset() {
    gen_mb_reset_();
}

void forward_step(const int* toks, int n, int p0, std::vector<float>* logits) {
    gen_mb_fwd_(toks, n, p0, (void*)logits);
}

int vocab() {
    return gen_mb_vocab_();
}

}}  // namespace baloon::model_backend

