// model_weights.cu - weight-loading entry points of the real-model backend. This translation unit compiles the weights part
// (qwen35_weights.cu) into whatever links model_weights.o, so the generate program gets the loader with it.
#include "baloon/model_weights.hpp"

// The weights part is compiled into this object with weak linkage: model_weights.o links alone (a build that names no
// qwen35_weights.o) or beside qwen35_weights.o, whose strong definitions then win, and every function below takes the
// baloon::qwen35 types model_weights.hpp declares, so load_text_weights here is the one the header names.
#define BALOON_QWEN35_WEIGHTS_EMBEDDED
#define BALOON_Q35W_DEF __attribute__((weak))
#include "qwen35_weights.cu"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace baloon {
namespace genmodel {

bool verify_config(const std::string& dir) {
    qwen35::Config cfg;
    qwen35::TensorIndex idx;
    std::vector<std::string> shards;
    std::string err;
    if (!qwen35::read_config(dir, cfg, err) || !qwen35::read_safetensors_headers(dir, idx, shards, err)) {
        fprintf(stderr, "model_weights: %s\n", err.c_str());
        return false;
    }
    const std::string prefix = qwen35::text_prefix(idx);
    if (prefix.empty()) { fprintf(stderr, "model_weights: no embed_tokens.weight in %s\n", dir.c_str()); return false; }
    if (!qwen35::check_text_groups(idx, cfg, prefix, err)) { fprintf(stderr, "model_weights: %s\n", err.c_str()); return false; }
    return true;
}

int weight_file_count(const std::string& dir) {
    int count = 0;
    DIR* d = opendir(dir.c_str());
    if (!d) return 0;
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
        const char* n = e->d_name;
        const size_t len = strlen(n);
        if (len > 12 && strcmp(n + len - 12, ".safetensors") == 0) ++count;
    }
    closedir(d);
    return count;
}

bool load_text_weights(const std::string& dir, const qwen35::LoadOptions& opt, qwen35::ModelWeights& mw) {
    std::string err;
    if (qwen35::load_weights(dir, opt, mw, err)) return true;
    fprintf(stderr, "model_weights: %s\n", err.c_str());
    return false;
}

}  // namespace genmodel
}  // namespace baloon
