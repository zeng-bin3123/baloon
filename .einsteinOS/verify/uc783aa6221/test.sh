#!/bin/bash
# Unit uc783aa6221 test: runs the GPU unit test (opens a GPU device, checks sampler and indexer invariants).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_uc783aa_build}"
rc=0

echo "== uc783aa6221 GPU tests (NativeQsaIndexerAppend, NativeQsaScoreTiles, QsaDecodeChunking, NativeFlashAttnStep) =="
if [ -x "$OUT/test_uc783aa6221_gpu" ]; then
  timeout 300 "$OUT/test_uc783aa6221_gpu" | tee "$OUT/t_uc783aa.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "uc783aa6221 GPU tests FAILED"; rc=1; }
  grep -q "UC783AA6221 UNIT TESTS PASSED" "$OUT/t_uc783aa.log" || { echo "uc783aa6221 suite did not report PASSED"; rc=1; }
else
  echo "test_uc783aa6221_gpu not built"; rc=1
fi

if [ $rc -eq 0 ]; then
  echo "UC783AA6221 ALL CHECKS PASSED"
else
  echo "UC783AA6221 CHECKS FAILED"
fi
exit $rc

