#!/bin/bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
BIN="$ROOT/build/test_ufa9597749c"
[ -x "$BIN" ] || { echo "$BIN missing"; exit 1; }
timeout 600 "$BIN" 2>&1; r=$?
[ $r -eq 0 ] && echo "ALL UFA9597749C TESTS PASSED" || echo "FAIL (exit $r)"
exit $r
