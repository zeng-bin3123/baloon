#!/bin/bash
# Unit uae9dca27a5 tests. Exits non-zero if any check fails.
#  the GPU invariant suites (each opens a GPU device) linked against the NEW src/kernels/cuda objects.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0
cd "$ROOT/build" 2>/dev/null || { echo "build dir missing (run build.sh)"; exit 2; }
for t in quant iq mmvq misc attn qsa_score kg; do
  BIN="$ROOT/build/test_uae_$t"
  [ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; continue; }
  echo "== test_uae_$t =="
  timeout 900 "$BIN" > "/tmp/uae_$t.log" 2>&1; r=$?
  tail -5 "/tmp/uae_$t.log"
  if [ $r -ne 0 ]; then echo "FAIL test_uae_$t (exit $r)"; rc=1; fi
done
[ $rc -eq 0 ] && echo "ALL UAE UNIT TESTS PASSED" || echo "UAE UNIT TESTS FAILED"
exit $rc
