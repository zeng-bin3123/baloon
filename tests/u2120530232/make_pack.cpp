// make_pack.cpp - writes a synthetic experts.bin of `n` S2 blobs (default 11: layer 0's experts 0..9 and the next blob)
// for the pool and parity tests when the machine has no real pack. usage: make_pack <out> [n]
#include <cstdio>
#include <cstdlib>

#include "synth_blob.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: make_pack <out> [n]\n"); return 2; }
    const int n = argc > 2 ? std::atoi(argv[2]) : 11;
    FILE* f = std::fopen(argv[1], "wb");
    if (!f) { std::perror(argv[1]); return 2; }
    for (int e = 0; e < n; ++e) {
        const auto b = u2120530232::make_blob(5000 + (uint64_t)e);
        if (std::fwrite(b.data(), 1, b.size(), f) != b.size()) { std::fclose(f); return 2; }
    }
    return std::fclose(f) == 0 ? 0 : 2;
}
