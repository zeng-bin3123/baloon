// model_weights.cu - weight-loading utilities for the real-model backend.
// verify_config reads config.json from the model directory and checks that the architecture
// matches the compiled constants. weight_file_count counts *.safetensors files.
#include "baloon/model_weights.hpp"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace baloon { namespace genmodel {

bool verify_config(const std::string& dir) {
    const std::string path = dir + "/config.json";
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "model_weights: cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string buf((size_t)sz, '\0');
    if ((long)fread(&buf[0], 1, (size_t)sz, f) != sz) { fclose(f); return false; }
    fclose(f);
    // Check key fields: num_hidden_layers=40, hidden_size=2048, num_experts=256, vocab_size=248320
    auto has = [&](const char* key, const char* val) -> bool {
        const std::string needle = std::string("\"") + key + "\":" + val;
        const std::string needle2 = std::string("\"") + key + "\": " + val;
        return buf.find(needle) != std::string::npos || buf.find(needle2) != std::string::npos;
    };
    if (!has("num_hidden_layers", "40")) { fprintf(stderr, "model_weights: num_hidden_layers != 40\n"); return false; }
    if (!has("hidden_size", "2048")) { fprintf(stderr, "model_weights: hidden_size != 2048\n"); return false; }
    if (!has("num_experts", "256")) { fprintf(stderr, "model_weights: num_experts != 256\n"); return false; }
    if (!has("vocab_size", "248320")) { fprintf(stderr, "model_weights: vocab_size != 248320\n"); return false; }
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

}}  // namespace baloon::genmodel

