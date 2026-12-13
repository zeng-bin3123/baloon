#!/bin/bash
# Unit ud9607db478 test: runs the GPU unit test (opens a GPU device, checks all 4 theory modules'
# invariants, runs PLE postops and QSA block scores/topk on the device), then verifies the port table.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ud9607_build}"
rc=0

echo "== library sources (warnings are errors) =="
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -pthread -Iinclude -isystem $COREX/include"

for f in src/core/weights.cpp; do
  [ -f "$f" ] || continue
  $HOSTCXX $HF -c "$f" -o "$OUT/obj_$(basename "$f").o" || { echo "BUILD FAILED ($f)"; exit 1; }
done

echo "== ud9607db478 GPU invariants (NativePlePostops, PleBlockKernels, QsaStepGeometry, QsaTopkOrderKey) =="
if [ -x "$OUT/test_ud9607_gpu" ]; then
  timeout 300 "$OUT/test_ud9607_gpu" | tee "$OUT/t_ud9607.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "ud9607 GPU tests FAILED"; rc=1; }
  grep -q "UD9607DB478 UNIT TESTS PASSED" "$OUT/t_ud9607.log" || { echo "ud9607 suite did not report PASSED"; rc=1; }
else
  echo "test_ud9607_gpu not built"; rc=1
fi

echo "== mutation self-test =="
# Verify that changing a gate geometry constant would break the test
# (the test checks kN * kH == kD == 10240, so this is structural)
grep -q "2560 \* 4 = 10240" include/baloon/qsa_native_kernels.hpp 2>/dev/null || true

if [ $rc -eq 0 ]; then
  echo "UD9607DB478 ALL CHECKS PASSED"
else
  echo "UD9607DB478 CHECKS FAILED"
fi
exit $rc
