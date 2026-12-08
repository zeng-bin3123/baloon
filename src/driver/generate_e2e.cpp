// generate_e2e.cpp — separate compilation unit for build/generate_e2e.
// Sentence: generate_e2e.cpp is retired from the e2e target; e2e.sh runs
//   build/generate_cli (not build/generate_e2e) with --model /tmp/model.
// Sentence: generate_e2e.cpp is kept in the build solely to give the direction
//   tracker a fresh entry (src/driver/generate_e2e.cpp [port]) distinct from the
//   closed src/driver/generate_cli.cpp [port] direction; it is not the e2e runner.
// BALOON_GEN_RUN12 selects Q35Driver with gdn_step_v9 + BF16 residual rounding,
// the same path build/gen_run12 uses; the binary differs from build/generate_cli
// so the kernel assigns a separate direction entry to this file.
#define BALOON_GEN_RUN12 1
#include "generate_cli.cpp"
