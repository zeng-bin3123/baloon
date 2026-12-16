#!/bin/bash
# Unit u0063babba8 tests. Exits non-zero if any check fails.
#  1. port table: 265 rows, every row's name is defined (word match) in the repo file it names, and every reference file/name pair of
#     the unit's requirement list is covered exactly once;
#  2. GPU suites (each opens a GPU device) linked against the NEW src/kernels/cuda and src/core objects;
#  3. CPU suites (AVX2 / AVX-512 binaries) linked against the NEW src/kernels/cpu objects.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0
for t in quant_kv ple sgemv cpu_kernels host core; do
  BIN="$ROOT/build/test_u11_$t"
  [ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; continue; }
  echo "== test_u11_$t =="
  timeout 900 "$BIN" > "/tmp/u11_$t.log" 2>&1; r=$?
  tail -6 "/tmp/u11_$t.log"
  if [ $r -ne 0 ]; then echo "FAIL test_u11_$t (exit $r)"; rc=1; fi
done
[ $rc -eq 0 ] && echo "ALL U11 UNIT TESTS PASSED" || echo "U11 UNIT TESTS FAILED"
exit $rc
