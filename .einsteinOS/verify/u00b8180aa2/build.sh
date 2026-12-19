#!/bin/bash
# Unit u00b8180aa2 (Q2Avx2Fallback, Q2ExpertDotKernel):
#   compiles src/kernels/cpu/q2_avx2.cpp with -mavx2 -mf16c -mfma and links the unit test.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX="${COREX:-/usr/local/corex}"
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

echo "== whole-project build (u0063babba8) =="
bash .einsteinOS/verify/u0063babba8/build.sh

OUT="/tmp/baloon_u00b8_build"; rm -rf "$OUT"; mkdir -p "$OUT"
ISA="-mavx2 -mf16c -mfma"
HF="-std=c++17 -O2 -ffp-contract=off -Iinclude -Isrc $ISA"

echo "== compile src/kernels/cpu/q2_avx2.cpp ($ISA) =="
"$CLANG" $HF -c src/kernels/cpu/q2_avx2.cpp -o "$OUT/q2_avx2.o"

echo "== compile test_q2_avx2_unit.cpp =="
"$CLANG" $HF -Itests -c tests/u00b8/test_q2_avx2_unit.cpp -o "$OUT/test_q2_avx2_unit.o"

echo "== link test binary =="
"$CLANG" "$OUT/test_q2_avx2_unit.o" "$OUT/q2_avx2.o" -o "$OUT/test_u00b8_q2_avx2" -lpthread

echo "BUILD OK"

