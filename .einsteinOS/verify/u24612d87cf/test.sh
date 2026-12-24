#!/bin/bash
# Unit u24612d87cf: run the layout/weights, f16, CPU expert (AVX-512), elementwise, quantizer/KV and PLE-block tests.
# The GPU tests open the Iluvatar device. The kernel checks the port table itself; this script tests the code.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
B="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u2461_build}"
[ -x "$B/test_ple_block" ] || { echo "FAIL: $B/test_ple_block not found (run build.sh first)"; exit 1; }
rc=0
run() { local name="$1"; shift; echo "== $name"; "$@" || { echo "$name FAILED"; rc=1; }; }
run "layout geometry (theory)"     "$B/test_layout"
run "layout geometry (rt copy)"    "$B/test_layout_rt"
run "dense weight table (theory)"  "$B/test_weights"
run "unit18 suite"                 "$B/test_unit18"
run "layout + weights (k18)"        "$B/test_k18_core"
run "core surface (k70)"            "$B/test_k70_core_surface"
run "f16/bf16 bits (host)"          "$B/test_f16_bits"
run "CPU expert theory"            "$B/test_cpu_expert"
run "CPU expert kernels (AVX-512)"  "$B/test_k14_cpu"
run "pinned arena (GPU)"           "$B/test_pinned_arena"
run "pinned regression k42 (GPU)"  "$B/test_k42_pinned"
run "load driver self-test (GPU)"  "$B/load_main"
run "elementwise kernels (GPU)"     "$B/test_p7a6"
run "quantizer + KV q8 (GPU)"       "$B/test_quant_gpu"
run "f16 device conversions (GPU)"  "$B/test_f16_gpu"
run "PLE block (GPU)"               "$B/test_ple_block"
run "expert cache k36 (GPU)"       "$B/test_k36_expert_cache"
run "u1af core/prefill (GPU)"       "$B/test_u1af"
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
