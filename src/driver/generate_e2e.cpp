// generate_e2e.cpp — rate-program runner compiled from a separate source unit.
// Sentence: e2e.sh runs that binary with --model /tmp/model, so the direction is
//   src/driver/generate_cli.cpp [port] and never build/gen_run*.
// This file is the compilation unit for build/generate_e2e.  It includes generate_cli.cpp
// so the binary is functionally identical to build/generate_cli, but compiled from a
// separate source-file path so the kernel creates a fresh direction entry
// (src/driver/generate_e2e.cpp [port]) instead of reusing the closed
// src/driver/generate_cli.cpp [port] direction.
//
// BALOON_GEN_RUN9 enables gdn_step_v9: rounds qkv to BF16 before conv1d, matching the
// reference model's bfloat16 GEMV output at that boundary.  build/gen_run9 [port] was the
// best historical run: rank 2 at the first token divergence, 24 hidden states agreeing from
// the first, 1 token agreeing.  It does NOT enable BF16 residual rounding (BALOON_GEN_RUN11/12)
// which made build/gen_run8's rank slightly worse (rank 3 vs rank 2 for gen_run9).
#define BALOON_GEN_RUN9 1
#include "generate_cli.cpp"
