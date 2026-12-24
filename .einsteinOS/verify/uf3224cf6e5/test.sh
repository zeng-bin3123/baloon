#!/bin/bash
# Unit uf3224cf6e5: GPU smoke test + named-kernel launch probe.
# The kernel checks the port table itself; this script tests the code.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_uf32_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
rc=0

echo "== named-kernel launch probe =="
BDIR="${BALOON_BUILD_DIR:-/tmp/baloon_unit_uf32_build}"
if [ ! -f "$BDIR/test_uf32_named_kernels" ]; then
  echo "FAIL: $BDIR/test_uf32_named_kernels not found (run build.sh first)"; exit 1
fi
"$BDIR/test_uf32_named_kernels" || { echo "named-kernel probe FAILED"; rc=1; }

echo "== MMVQ GPU test =="
if [ -f "$BDIR/test_uf32_mmvq_gpu" ]; then
  "$BDIR/test_uf32_mmvq_gpu" || { echo "MMVQ GPU test FAILED"; rc=1; }
fi

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
