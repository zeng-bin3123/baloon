// test_overlap.cpp - exercises Timing struct, check() and main() from src/core/overlap_main.cpp.
// overlap_main.cpp is a standalone executable; we test it by running it as a subprocess.
// This file only verifies the binary was built and runs without crashing.
#include "check.hpp"
#include <cstdlib>
#include <cstdio>

void test_overlap_runs() {
    // The overlap binary is built by build.sh; we run it with a small buffer size.
    const char* bin = std::getenv("OVERLAP_BIN");
    if (!bin || !bin[0]) {
        // If not set, try the default build location
        bin = "/tmp/baloon_unit_u8f88_build/overlap_main";
    }
    // Check that the binary exists and runs (exit 0).
    char cmd[512];
    std::snprintf(cmd, sizeof(cmd), "%s 0 1024 >/dev/null 2>&1", bin);
    int rc = std::system(cmd);
    // On systems without CUDA, the binary prints "CUDA not available" and still exits 0.
    CHECK(WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
}

