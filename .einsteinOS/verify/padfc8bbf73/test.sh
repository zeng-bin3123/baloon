#!/bin/bash
# Unit padfc8bbf73: invariants of the CPU expert kernels (feature gate, oracle switch, Q8_1 quantization,
# GGUF Q2_0 row dots vs an independent model, blob-layout expert VNNI vs scalar / multi vs single / row-range tiling).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_padf_test}"; rm -rf "$OUT"; mkdir -p "$OUT"
CXX=/usr/local/corex/bin/clang++; [ -x "$CXX" ] || CXX=g++
ISA="${EINSTEINOS_ISA_FLAGS:--mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma}"
F="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
$CXX $F $ISA tests/k82_port_padfc8bbf73/test_padf.cpp src/cpu/expert_q2.cpp -o "$OUT/t" || exit 2
if "$OUT/t"; then echo "TEST OK"; else echo "TEST FAILED"; exit 1; fi
