#!/bin/bash
# Unit p81030368e8: runs the invariant test for KV-Q8, fused-GR, IQ4 geometry and GDN switch.
# Port table correctness is verified by the kernel. This unit introduces 0 code files,
# so there are no mutant tests (nothing to mutate).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p810_test}"; rm -rf "$OUT"; mkdir -p "$OUT"
CXX=/usr/local/corex/bin/clang++; [ -x "$CXX" ] || CXX=g++
F="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
$CXX $F tests/k81_port_p810/test_p810.cpp -o "$OUT/t" || exit 2
"$OUT/t" && echo "TEST OK"
